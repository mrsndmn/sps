"""Orthrus-recipe training of anchored slot drafts on a frozen Qwen3."""

import contextlib
import json
import os
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AutoModelForCausalLM

from experiments.qwen_slot_orthrus import DATA_FILES, SlotOrthrusRun, check_corpus
from modeling.models.sps.pretrained import PretrainedSPS
from training.checkpoint_files import link_alias
from workloads.adaptation.qwen_slot import export
from workloads.adaptation.qwen_slot_mtp import pristine_real_path, real_path_drift
from workloads.adaptation.slot_anchors import (
    PROJECTIONS,
    TWINNED,
    AnchoredSlots,
    TwinnedSlots,
    attach_anchored_projections,
    block_kl,
    block_targets,
    cosine_schedule,
    dense_logits,
    horizon_metrics,
    round_tokens,
    sample_anchors,
    set_real_count,
    teacher_states,
)
from workloads.evaluation.paper_benchmarks import digest, write_json


def corpus_at(root, split, context):
    """Packed rows and assistant masks of one split under an arbitrary data root."""
    tokens = np.memmap(Path(root) / f"{split}.bin", mode="r", dtype=np.uint32)
    assistant = np.memmap(Path(root) / f"{split}.mask.bin", mode="r", dtype=np.uint8)
    if len(tokens) != len(assistant) or len(tokens) % context:
        raise ValueError(f"Unexpected {split} corpus lengths")
    return tokens.reshape(-1, context), assistant.reshape(-1, context)


def corpus(run, split):
    """Packed rows and assistant masks of one split."""
    return corpus_at(run.data, split, run.context)


def evaluation_sets(run):
    """Named corpus roots scored on validation and held-out test rows."""
    sets = getattr(run, "evaluation_sets", None)
    return tuple(sets) if sets else (("own", run.data),)


def scores_record(scores):
    """Keep the historical flat record for one own-data set; name every other set."""
    if len(scores) == 1 and "own" in scores:
        return scores["own"]
    return dict(sets=scores)


def verify_data(run):
    check_corpus(run)
    for name, expected in zip(DATA_FILES, run.data_sha, strict=True):
        if not expected or digest(run.data / f"{name}.bin") != expected:
            raise ValueError(f"Wrong {name} corpus")


def load_model(run, device):
    base = AutoModelForCausalLM.from_pretrained(
        run.snapshot, attn_implementation="sdpa", dtype=torch.float32
    )
    sps = PretrainedSPS(base)
    # A `qkvon` cell trains the set Orthrus does: the output projection and the
    # query and key norms join the q, k, v copies.
    twinned = run.trainable == "qkvon"
    attach_anchored_projections(sps, TWINNED if twinned else PROJECTIONS)
    slots = TwinnedSlots if twinned else AnchoredSlots
    return slots(sps, run.horizons, run.embeddings, run.mask, backend=run.backend).to(device)


def check_trainable(model):
    """Fail unless only the slot copies of the trained kinds and the embeddings train."""
    names = dict(model.named_parameters())
    expected = {"embeddings"} | {
        f"backbone.model.layers.{index}.self_attn.{name}.slot.weight"
        for index in range(len(model.backbone.model.layers))
        for name in model.kinds
    }
    if {n for n, p in names.items() if p.requires_grad} != expected:
        raise RuntimeError("Unexpected trainable parameters")


def microbatch(tokens, assistant, index, run, device):
    """One sequence, its sampled anchors and the valid (anchor, horizon) pairs.

    Rows repeat cyclically, but the anchor seed follows the linear index, so a
    second pass over the corpus draws fresh anchors for the same sequence.
    """
    position = index % len(tokens)
    row = torch.tensor(tokens[position].astype("int64"), device=device)[None]
    mask = torch.tensor(assistant[position].astype("int64"), device=device)[None]
    generator = torch.Generator(device=device)
    generator.manual_seed((run.seed + 1_000_003 * index) % 2**63)
    anchors = sample_anchors(mask, run.anchors, generator)
    teacher, valid = block_targets(row, mask, anchors, run.horizons)
    return row, anchors, teacher, valid


def logits(model, hidden):
    return F.linear(hidden, model.backbone.lm_head.weight)


@torch.no_grad()
def sanity(model, input_ids, anchors):
    """Real-path parity, the dense reference and FlexAttention agreement, in fp32."""
    model.set_backend("sdpa")
    set_real_count(model, input_ids.shape[1])
    reference = model.backbone(input_ids, use_cache=False).logits
    real, slots = model(input_ids, anchors)
    # Every comparison reorders fp32 reductions over row tensors of different
    # shape, so the bounds are set by rounding at the scale of real logits.
    torch.testing.assert_close(logits(model, real), reference, rtol=1e-4, atol=2e-3)
    report = dict(real=float((logits(model, real) - reference).abs().max()))
    # The interleaved reference knows the q, k, v copies only; a twinned cell
    # is covered by the routing tests instead.
    if model.kinds == PROJECTIONS and not model.shared and not model.bidirectional:
        dense = dense_logits(model, input_ids, anchors)
        torch.testing.assert_close(logits(model, slots), dense, rtol=1e-3, atol=5e-3)
        report["dense"] = float((logits(model, slots) - dense).abs().max())
    model.set_backend("flex_attention")
    wide_real, wide_slots = model(input_ids, anchors)
    torch.testing.assert_close(wide_real, real, rtol=1e-3, atol=1e-2)
    torch.testing.assert_close(wide_slots, slots, rtol=1e-3, atol=1e-2)
    report.update(
        flex_real=float((wide_real - real).abs().max()),
        flex_slots=float((wide_slots - slots).abs().max()),
    )
    return report


@torch.no_grad()
def validate(model, rows, assistant, run, device):
    """Per-horizon KL and greedy agreement with the teacher on fixed rows.

    `round_tokens` is what a round commits under either serving loop: `anchored`
    drafts read slots 1..k of the group anchored on the pending token;
    `previous_group` reads slots 2..k+1 of the group before it, as the fused
    loop serves them.
    """
    sums = torch.zeros(run.horizons, 3, dtype=torch.float64, device=device)
    for index in range(len(rows)):
        row, anchors, teacher, valid = microbatch(rows, assistant, index, run, device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            real, slots = model(row, anchors)
            sums += horizon_metrics(
                slots,
                teacher_states(real, teacher),
                model.backbone.lm_head.weight,
                valid,
                run.chunk,
            )
    kl, agreement, pairs = sums.cpu().unbind(1)
    total = int(pairs.sum())
    if not total:
        raise ValueError("No valid anchor pairs in the scored rows")
    per_horizon = [
        dict(
            horizon=horizon + 1,
            pairs=int(count),
            kl=float(k / count),
            agreement=float(a / count),
        )
        for horizon, (k, a, count) in enumerate(
            zip(kl.tolist(), agreement.tolist(), pairs.tolist(), strict=True)
        )
    ]
    agreements = [entry["agreement"] for entry in per_horizon]
    return dict(
        kl=float(kl.sum() / total),
        agreement=float(agreement.sum() / total),
        pairs=total,
        per_horizon=per_horizon,
        round_tokens={
            loop: round_tokens(agreements, run.horizons - 1, first)
            for loop, first in (("anchored", 1), ("previous_group", 2))
        },
    )


@torch.no_grad()
def evaluate_checkpoint(run, work):
    """Score a slots-only checkpoint on every evaluation set and split."""
    device = torch.device("cuda", 0)
    torch.cuda.set_device(0)
    model = load_model(run, device).eval()
    state = torch.load(run.checkpoint, map_location="cpu", weights_only=True)
    names = dict(model.named_parameters())
    trainable = {n for n, p in names.items() if p.requires_grad}
    if set(state["trainable"]) != trainable or state["run"]["config"] != run.config:
        raise RuntimeError("Unexpected checkpoint for evaluation")
    with torch.no_grad():
        for name, value in state["trainable"].items():
            names[name].copy_(value)
    results = {}
    for set_name, root in evaluation_sets(run):
        for split in ("val", "test"):
            rows, assistant = (
                part[: run.val_rows] for part in corpus_at(root, split, run.context)
            )
            results[f"{set_name}-{split}"] = validate(
                model, rows, assistant, run, device
            )
    report = dict(
        config=run.config,
        checkpoint=str(run.checkpoint),
        step=state["step"],
        sets=results,
    )
    write_json(Path(work) / "heldout.json", report)
    return report


def identity(run):
    record = dict(
        config=run.config,
        horizons=run.horizons,
        anchors=run.anchors,
        steps=run.steps,
        batch=run.batch,
        lr=run.lr,
        warmup=run.warmup,
        seed=run.seed,
        context=run.context,
        source=run.source,
        backend=run.backend,
        data=list(run.data_sha),
    )
    if getattr(run, "evaluation_sets", None):
        record["evaluation_sets"] = [
            (name, str(root)) for name, root in run.evaluation_sets
        ]
    return record


def save(path, model, optimizer, step, run):
    """Slots-only checkpoint: the trainable weights, optimizer state and run identity."""
    temporary = path.with_suffix(".tmp")
    torch.save(
        dict(
            trainable={
                name: parameter.detach().cpu()
                for name, parameter in model.named_parameters()
                if parameter.requires_grad
            },
            optimizer=optimizer.state_dict(),
            step=step,
            run=identity(run),
        ),
        temporary,
    )
    temporary.replace(path)


def restore(path, model, optimizer, run):
    """Reload a slots-only checkpoint of the same run and return the next step."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    names = dict(model.named_parameters())
    # The trainable set follows from the cell, so a difference means the cell was
    # redefined after the checkpoint.
    if state["run"] != identity(run) or set(state["trainable"]) != {
        n for n, p in names.items() if p.requires_grad
    }:
        raise RuntimeError("Resume provenance mismatch")
    with torch.no_grad():
        for name, value in state["trainable"].items():
            names[name].copy_(value)
    optimizer.load_state_dict(state["optimizer"])
    return state["step"]


def stats(times):
    return dict(
        max=max(times, default=0.0),
        median=float(np.median(times)) if times else 0.0,
    )


def roles():
    """Global rank, local rank and world size of this process.

    The global rank shards the batch and gates rank-zero work. The local rank
    only selects the device; the two differ on every node after the first.
    """
    return (
        int(os.environ["RANK"]),
        int(os.environ["LOCAL_RANK"]),
        int(os.environ["WORLD_SIZE"]),
    )


def batch_rows(run, step, rank, world):
    """Rows of the global batch that one rank handles."""
    first = step * run.batch + rank
    return [first + index * world for index in range(run.batch // world)]


def train(run, work):
    rank, local, world = roles()
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    # Across nodes the other ranks wait at barriers while rank zero checks the data
    # and the kernels, which can outlast the default ten minutes.
    dist.init_process_group("nccl", timeout=timedelta(hours=1))
    if (dist.get_rank(), dist.get_world_size()) != (rank, world):
        raise ValueError("Unexpected process topology")
    if world != run.gpus or run.batch % run.gpus:
        raise ValueError("Unexpected batch topology")
    accumulation = run.batch // world
    torch.manual_seed(run.seed)
    if rank == 0:
        verify_data(run)
    dist.barrier()
    rows, assistant = corpus(run, "train")
    if run.batch > len(rows) or run.steps * run.batch > run.epochs * len(rows):
        raise ValueError("Training range exceeds the corpus epoch budget")
    val_sets = {
        name: tuple(part[: run.val_rows] for part in corpus_at(root, "val", run.context))
        for name, root in evaluation_sets(run)
    }
    test_sets = {
        name: tuple(part[: run.val_rows] for part in corpus_at(root, "test", run.context))
        for name, root in evaluation_sets(run)
    }
    model = load_model(run, device).eval()
    head = model.backbone.lm_head.weight
    names = dict(model.named_parameters())
    check_trainable(model)
    trainable = [p for p in names.values() if p.requires_grad]
    probe = run.phase == "probe"
    report = pristine = None
    if rank == 0:
        length = 2 * run.horizons
        ids = torch.tensor(rows[0, :length].astype("int64"), device=device)[None]
        anchors = torch.arange(length - run.horizons, device=device)[None]
        report = sanity(model, ids, anchors)
        if not probe:
            pristine = pristine_real_path(model)
    dist.barrier()
    optimizer = torch.optim.AdamW(
        trainable, lr=run.lr, betas=tuple(run.betas), weight_decay=run.decay
    )
    scheduler = cosine_schedule(optimizer, round(run.steps * run.warmup), run.steps)
    start = 0
    if not probe and (work / "latest.pt").exists():
        start = restore(work / "latest.pt", model, optimizer, run)
        for _ in range(start):
            scheduler.step()
    if pristine is not None and (drifted := real_path_drift(model, pristine)):
        raise RuntimeError(f"Checkpoint real path differs from the base model: {drifted[:3]}")
    ddp = DDP(model, device_ids=[local], broadcast_buffers=False)
    initial = time.monotonic()
    times, pairs, sequences = [], 0, 0

    for step in range(start, run.steps):
        optimizer.zero_grad(set_to_none=True)
        batch = [
            microbatch(rows, assistant, index, run, device)
            for index in batch_rows(run, step, rank, world)
        ]
        supervised = [int(valid.sum()) for *_, valid in batch]
        pairs += sum(supervised)
        sequences += len(batch)
        denominator = torch.tensor(sum(supervised), dtype=torch.float64, device=device)
        dist.all_reduce(denominator)
        if denominator == 0:
            raise RuntimeError("No supervised anchor pairs")
        scale = world / denominator.item()
        torch.cuda.synchronize()
        began = time.monotonic()
        summed = torch.zeros((), dtype=torch.float32, device=device)
        for index, (row, anchors, teacher, valid) in enumerate(batch):
            sync = (
                contextlib.nullcontext() if index == accumulation - 1 else ddp.no_sync()
            )
            with sync, torch.autocast("cuda", dtype=torch.bfloat16):
                real, slots = ddp(row, anchors)
                loss, _ = block_kl(
                    slots, teacher_states(real, teacher), head, valid, run.chunk
                )
                (loss * scale).backward()
            summed += loss.detach()
        # The logged mean must span the whole global batch, not this rank's share.
        dist.all_reduce(summed)
        norm = torch.nn.utils.clip_grad_norm_(trainable, run.clip)
        if not torch.isfinite(norm):
            raise RuntimeError("Nonfinite slot gradient")
        optimizer.step()
        scheduler.step()
        torch.cuda.synchronize()
        elapsed = time.monotonic() - began
        # The first step pays for kernel compilation.
        if step:
            times.append(elapsed)
        if rank == 0:
            print(
                json.dumps(
                    dict(
                        step=step + 1,
                        kl=float(summed / denominator),
                        seconds=elapsed,
                        gradient_norm=norm.item(),
                    )
                ),
                flush=True,
            )
        milestone = (step + 1) % run.interval == 0 or step + 1 == run.steps
        if milestone and not probe:
            dist.barrier()
            if rank == 0:
                if drifted := real_path_drift(model, pristine):
                    raise RuntimeError(f"Real path drifted during training: {drifted[:3]}")
                scores = {
                    name: validate(model, eval_rows, eval_assistant, run, device)
                    for name, (eval_rows, eval_assistant) in val_sets.items()
                }
                score = scores_record(scores)
                save(work / "latest.pt", model, optimizer, step + 1, run)
                with (work / "metrics.jsonl").open("a") as stream:
                    stream.write(json.dumps(dict(step=step + 1, **score)) + "\n")
                print(json.dumps(dict(step=step + 1, validation=score)), flush=True)
            dist.barrier()
        if time.monotonic() - initial > run.timeout_hours * 3600:
            raise TimeoutError(f"Training exceeded the {run.timeout_hours}-hour cap")

    dist.barrier()
    if probe:
        measured = torch.tensor(
            [*stats(times).values(), pairs / max(1, sequences)], device=device
        )
        dist.all_reduce(measured, op=dist.ReduceOp.MAX)
        if rank == 0:
            write_json(
                work / "probe.json",
                dict(
                    run=identity(run),
                    gpus=world,
                    sanity=report,
                    seconds=dict(zip(("max", "median"), measured[:2].tolist(), strict=True)),
                    pairs_per_sequence=float(measured[2]),
                    peak_memory_bytes=torch.cuda.max_memory_allocated(device),
                ),
            )
    elif rank == 0:
        if drifted := real_path_drift(model, pristine):
            raise RuntimeError(f"Real path drifted during training: {drifted[:3]}")
        if not (work / "final.pt").exists():
            # A resume at the last step skips the milestone that writes final.pt.
            save(work / "final.pt", model, optimizer, run.steps, run)
        link_alias(work / "final.pt", work / "latest.pt")
        test_scores = {
            name: validate(model, eval_rows, eval_assistant, run, device)
            for name, (eval_rows, eval_assistant) in test_sets.items()
        }
        final = scores_record(test_scores)
        write_json(work / "heldout.json", final)
        export(
            model,
            run,
            work / "model",
            embeddings=model.embeddings.expand(run.horizons, -1).contiguous(),
            sps_horizons=run.horizons,
        )
        config = work / "model" / "config.json"
        write_json(
            config,
            dict(
                json.loads(config.read_text()),
                slot_mask=run.mask,
                slot_embeddings=run.embeddings,
            ),
        )
        write_json(
            work / "trained.json",
            dict(
                run=identity(run),
                heldout=final,
                seconds=stats(times),
                trainable=sum(p.numel() for p in trainable),
                export=str(work / "model"),
                export_sha=digest(work / "model" / "slot.safetensors"),
            ),
        )
    dist.barrier()
    dist.destroy_process_group()
