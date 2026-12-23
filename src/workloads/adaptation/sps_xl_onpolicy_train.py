"""Train anchored XL drafters on the on-policy FineWeb-Edu corpus."""

import contextlib
import json
import os
import time
from datetime import timedelta

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from experiments.sps_xl_onpolicy import DATA_BYTES, DraftTrain
from workloads.adaptation.qwen_slot_orthrus import batch_rows, roles, stats
from workloads.adaptation.slot_anchors import (
    block_ce,
    block_kl,
    block_targets,
    cosine_schedule,
    teacher_logp,
    teacher_states,
)
from workloads.adaptation.sps_xl_anchors import (
    build_draft,
    check_trainable,
    fingerprint,
    join,
)
from workloads.adaptation.sps_xl_draft import (
    document_starts,
    horizon_metrics,
    load_backbone,
    predicts_from_slots,
    teacher_pass,
)
from workloads.evaluation.paper_benchmarks import digest, write_json


def masked_rows(root, split, context):
    tokens = np.memmap(root / f"{split}.bin", mode="r", dtype=np.uint16)
    mask = np.memmap(root / f"{split}.mask.bin", mode="r", dtype=np.uint8)
    if len(tokens) != len(mask) or len(tokens) % context:
        raise ValueError(f"Unexpected {split} corpus lengths")
    return tokens.reshape(-1, context), mask.reshape(-1, context)


def validate_data(run):
    root = run.data_dir
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest["arm"] != run.arm or manifest["context"] != run.context:
        raise ValueError("On-policy manifest does not match the run")
    for name, expected in manifest["sha256"].items():
        if digest(root / name) != expected:
            raise ValueError(f"Digest mismatch for {name}")
    for split, rows in manifest["rows"].items():
        if split in ("train", "val", "test") and rows <= 0:
            raise ValueError(f"Empty {split} split")
    corpus = run.corpus_dir / "val.bin"
    if corpus.stat().st_size != DATA_BYTES["val"]:
        raise ValueError("Unexpected off-policy validation corpus size")
    if not run.checkpoint.is_file():
        raise ValueError(f"Missing backbone checkpoint {run.checkpoint}")


def eval_rows(root, split, run):
    if (root / "test.bin").is_file():
        tokens, mask = masked_rows(root, split, run.context)
        return tokens[: run.val_rows], mask[: run.val_rows]
    path = root / "val.bin"
    tokens = np.memmap(path, mode="r", dtype=np.uint16)
    rows = tokens[: (len(tokens) // run.context) * run.context].reshape(
        -1, run.context
    )
    if split == "val":
        return rows[: run.val_rows], None
    return rows[run.val_rows : 2 * run.val_rows], None


def microbatch(rows, masks, index, run, device, eos):
    """One row, sampled anchors and valid (anchor, horizon) pairs.

    With a mask, only pairs whose whole gap is on-policy output are supervised;
    without one, the off-policy stream is supervised over non-EOS tokens.
    """
    position_index = index % len(rows)
    tokens = torch.tensor(rows[position_index].astype("int64"), device=device)[None]
    position = torch.arange(run.context, device=device)
    ends = tokens == eos
    if masks is None:
        assistant = (~ends).long()
        allowed = ~ends[:, :-1] & (
            position[None, :-1] <= run.context - 1 - run.horizons
        )
    else:
        assistant = torch.tensor(
            masks[position_index].astype("int64"), device=device
        )[None]
        allowed = (
            assistant[:, 1:].bool()
            & ~ends[:, :-1]
            & (position[None, :-1] <= run.context - 1 - run.horizons)
        )
    generator = torch.Generator(device=device)
    generator.manual_seed((run.seed + 1_000_003 * index) % 2**63)
    keys = torch.rand(allowed.shape, generator=generator, device=device)
    anchors = torch.where(allowed, keys, 2.0).topk(run.anchors, dim=1, largest=False).indices
    starts = document_starts(tokens, anchors, eos)
    teacher, valid = block_targets(tokens, assistant, anchors, run.horizons)
    labels = torch.gather(tokens, 1, (teacher + 1).flatten(1)).reshape_as(teacher)
    positions = (anchors[:, :, None] + torch.arange(run.horizons, device=device)).reshape(
        1, -1
    )
    return tokens, anchors, starts, positions, teacher, valid, labels


@torch.no_grad()
def sanity(backbone, draft, row, mask, run, device):
    slots = predicts_from_slots(backbone)
    eos = backbone.config.eos_token_id
    tokens = torch.tensor(row.astype("int64"), device=device)[None]
    precision = (
        torch.autocast(device.type, dtype=torch.bfloat16)
        if device.type == "cuda"
        else contextlib.nullcontext()
    )
    with precision:
        real, final = teacher_pass(backbone, tokens)
        _, anchors, _, positions, _, _, _ = microbatch(
            row[None], None if mask is None else mask[None], 0, run, device, eos
        )
        starts = document_starts(tokens, anchors, eos)
        inputs = torch.zeros(
            1, run.anchors * run.horizons, real[0].shape[-1], device=device
        )
        table = backbone.transformer.wte.weight
        first = inputs.view(1, run.anchors, run.horizons, -1)[:, :, 0]
        if slots:
            first[:] = table[backbone.config.predict_token_id].to(first.dtype)
            bound = anchors
        else:
            first[:] = table[tokens[0, anchors[0]]].to(first.dtype)
            bound = anchors - 1
        hidden = draft.rows(inputs, positions, bound, starts, real)
        draft_logp = backbone.lm_head(hidden[:, :, 0]).float().log_softmax(-1)
        teacher_logp = backbone.lm_head(final[:, anchors[0]]).float().log_softmax(-1)
    top = teacher_logp.argmax(-1)
    gap = (draft_logp - teacher_logp).gather(-1, top[..., None]).abs()
    return dict(
        anchors=run.anchors,
        top1_agreement=(draft_logp.argmax(-1) == top).float().mean().item(),
        max_logprob_drift=gap.max().item(),
    )


def identity(run):
    return dict(
        arm=run.arm,
        trainable=run.trainable,
        checkpoint=run.checkpoint.name,
        steps=run.steps,
        batch=run.batch,
        lr=run.lr,
        warmup=run.warmup,
        seed=run.seed,
        horizons=run.horizons,
        anchors=run.anchors,
        context=run.context,
        loss=getattr(run, "loss", "kl"),
        horizon_decay=getattr(run, "horizon_decay", None),
        data_manifest=digest(run.data_dir / "manifest.json"),
    )


def save(path, draft, optimizer, step, run, pairs, sequences):
    temporary = path.with_suffix(".tmp")
    torch.save(
        dict(
            trainable={
                name: parameter.detach().cpu()
                for name, parameter in draft.named_parameters()
                if parameter.requires_grad
            },
            optimizer=optimizer.state_dict(),
            step=step,
            run=identity(run),
            pairs=pairs,
            sequences=sequences,
        ),
        temporary,
    )
    temporary.replace(path)


def restore(path, draft, optimizer, run):
    state = torch.load(path, map_location="cpu", weights_only=True)
    names = dict(draft.named_parameters())
    if state["run"] != identity(run) or set(state["trainable"]) != {
        name for name, parameter in names.items() if parameter.requires_grad
    }:
        raise RuntimeError("Resume provenance mismatch")
    with torch.no_grad():
        for name, value in state["trainable"].items():
            names[name].copy_(value)
    optimizer.load_state_dict(state["optimizer"])
    return (
        state["step"],
        int(state.get("pairs", 0)),
        int(state.get("sequences", 0)),
    )


@torch.no_grad()
def acceptance_counts(student, teacher, weight, valid, chunk):
    """Accepted prefix draft counts over anchors with all horizons valid."""
    batch, anchors, horizons = valid.shape
    total = batch * anchors
    student_flat = student.reshape(total, horizons, -1)
    teacher_flat = teacher.reshape(total, horizons, -1)
    valid_flat = valid.reshape(total, horizons)
    complete = valid_flat.all(dim=1)
    agree = torch.zeros(total, horizons, dtype=torch.bool, device=student.device)
    selected = (valid_flat & complete[:, None]).flatten().nonzero(as_tuple=False).flatten()
    rows_s = student_flat.reshape(total * horizons, -1)
    rows_t = teacher_flat.reshape(total * horizons, -1)
    flat_agree = agree.flatten()
    for start in range(0, len(selected), chunk):
        ids = selected[start : start + chunk]
        logp = F.log_softmax(F.linear(rows_s[ids], weight).float(), dim=-1)
        target = teacher_logp(rows_t[ids], weight)
        flat_agree[ids] = logp.argmax(-1) == target.argmax(-1)
    accepted = torch.zeros(total, dtype=torch.long, device=student.device)
    alive = torch.ones(total, dtype=torch.bool, device=student.device)
    for horizon in range(horizons):
        hit = agree[:, horizon] & alive
        accepted += hit.long()
        alive &= hit
    return torch.bincount(accepted[complete], minlength=horizons + 1)


@torch.no_grad()
def validate(backbone, draft, rows, masks, run, device):
    sums = torch.zeros(run.horizons, 5, dtype=torch.float64, device=device)
    accept_counter = torch.zeros(run.horizons + 1, dtype=torch.long, device=device)
    weight = backbone.lm_head.weight
    eos = backbone.config.eos_token_id
    for start in range(0, len(rows), run.group):
        tokens, anchors, starts, positions, teacher, valid, labels = join(
            [
                microbatch(rows, masks, index, run, device, eos)
                for index in range(start, min(len(rows), start + run.group))
            ]
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            real, final = teacher_pass(backbone, tokens)
            hidden = draft(positions, anchors, starts, real)
            reference = teacher_states(final, teacher)
            sums += horizon_metrics(
                hidden, reference, labels, weight, valid, run.chunk
            )
            accept_counter += acceptance_counts(
                hidden, reference, weight, valid, run.chunk
            )
    kl, agreement, text, teacher_text, pairs = sums.cpu().unbind(1)
    total = int(pairs.sum())
    if not total:
        raise ValueError("No valid anchor pairs in the scored rows")
    rates = agreement / pairs.clamp(min=1)
    rounds = 1 + rates.cumprod(0).sum().item()
    anchor_counts = accept_counter.cpu().tolist()
    anchor_total = int(sum(anchor_counts))
    if not anchor_total:
        raise ValueError("No complete anchor drafts in the scored rows")
    distribution = [count / anchor_total for count in anchor_counts]
    empirical_rounds = 1 + sum(index * share for index, share in enumerate(distribution))
    return dict(
        kl=float(kl.sum() / total),
        agreement=float(agreement.sum() / total),
        text_top1=float(text.sum() / total),
        teacher_top1=float(teacher_text.sum() / total),
        tokens_per_round=rounds,
        tokens_per_round_empirical=empirical_rounds,
        perfect_draft=distribution[-1],
        accepted_distribution=distribution,
        accepted_anchors=anchor_total,
        pairs=total,
        per_horizon=[
            dict(
                horizon=horizon + 1,
                pairs=int(count),
                kl=float(k / count),
                agreement=float(a / count),
                text_top1=float(t / count),
                teacher_top1=float(g / count),
            )
            for horizon, (k, a, t, g, count) in enumerate(
                zip(
                    kl.tolist(),
                    agreement.tolist(),
                    text.tolist(),
                    teacher_text.tolist(),
                    pairs.tolist(),
                    strict=True,
                )
            )
        ],
    )


def train(run: DraftTrain, work):
    rank, local, world = roles()
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    dist.init_process_group("nccl", timeout=timedelta(hours=1))
    if (dist.get_rank(), dist.get_world_size()) != (rank, world):
        raise ValueError("Unexpected process topology")
    if world != run.gpus or run.batch % (world * run.group):
        raise ValueError("Unexpected batch topology")
    accumulation = run.batch // world
    torch.manual_seed(run.seed)
    if rank == 0:
        validate_data(run)
    dist.barrier()
    rows, masks = masked_rows(run.data_dir, "train", run.context)
    if run.batch > len(rows) or run.steps * run.batch > run.epochs * len(rows):
        raise ValueError("Training range exceeds the corpus epoch budget")
    val_sets = {
        name: eval_rows(root, "val", run) for name, root in run.evaluation_sets
    }
    test_sets = {
        name: eval_rows(root, "test", run) for name, root in run.evaluation_sets
    }
    backbone = load_backbone(run.checkpoint, device)
    head = backbone.lm_head.weight
    eos = backbone.config.eos_token_id
    draft = build_draft(backbone, run).to(device)
    report = pristine = None
    if rank == 0:
        report = sanity(backbone, draft, rows[0], masks[0], run, device)
        if report["top1_agreement"] < 0.95:
            raise RuntimeError(f"First-horizon rows do not reproduce the model: {report}")
        pristine = fingerprint(backbone)
    dist.barrier()
    check_trainable(draft)
    if any(parameter.requires_grad for parameter in backbone.parameters()):
        raise RuntimeError("The backbone must stay frozen")
    trainable = [parameter for parameter in draft.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable, lr=run.lr, betas=tuple(run.betas), weight_decay=run.decay
    )
    scheduler = cosine_schedule(optimizer, round(run.steps * run.warmup), run.steps)
    start = 0
    base_pairs = base_sequences = 0
    if (work / "latest.pt").exists():
        start, base_pairs, base_sequences = restore(
            work / "latest.pt", draft, optimizer, run
        )
        for _ in range(start):
            scheduler.step()
    if pristine is not None and not torch.equal(fingerprint(backbone), pristine):
        raise RuntimeError("Backbone differs from its checkpoint after resume")
    ddp = DDP(draft, device_ids=[local], broadcast_buffers=False)
    initial = time.monotonic()
    times, local_pairs, local_sequences = [], 0, 0

    for step in range(start, run.steps):
        optimizer.zero_grad(set_to_none=True)
        micro = [
            microbatch(rows, masks, index, run, device, eos)
            for index in batch_rows(run, step, rank, world)
        ]
        supervised = [int(item[5].sum()) for item in micro]
        local_pairs += sum(supervised)
        local_sequences += len(micro)
        denominator = torch.tensor(sum(supervised), dtype=torch.float64, device=device)
        dist.all_reduce(denominator)
        if denominator == 0:
            raise RuntimeError("No valid anchor pairs")
        scale = world / denominator.item()
        torch.cuda.synchronize()
        began = time.monotonic()
        summed = torch.zeros((), dtype=torch.float32, device=device)
        loss_kind = getattr(run, "loss", "kl")
        loss_decay = getattr(run, "horizon_decay", None)
        for index in range(0, accumulation, run.group):
            tokens, anchors, starts, positions, teacher, valid, labels = join(
                micro[index : index + run.group]
            )
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                real, final = teacher_pass(backbone, tokens)
                reference = teacher_states(final, teacher)
            sync = (
                contextlib.nullcontext()
                if index + run.group >= accumulation
                else ddp.no_sync()
            )
            with sync, torch.autocast("cuda", dtype=torch.bfloat16):
                hidden = ddp(positions, anchors, starts, real)
                if loss_kind == "ce":
                    loss, _ = block_ce(hidden, labels, head, valid, loss_decay)
                else:
                    loss, _ = block_kl(hidden, reference, head, valid, run.chunk)
                (loss * scale).backward()
            summed += loss.detach()
            real = final = reference = None
        dist.all_reduce(summed)
        norm = torch.nn.utils.clip_grad_norm_(trainable, run.clip)
        if not torch.isfinite(norm):
            raise RuntimeError("Nonfinite draft gradient")
        optimizer.step()
        scheduler.step()
        torch.cuda.synchronize()
        elapsed = time.monotonic() - began
        if step:
            times.append(elapsed)
        if rank == 0:
            print(
                json.dumps(
                    dict(
                        step=step + 1,
                        objective=loss_kind,
                        loss=float(summed / denominator),
                        seconds=elapsed,
                        gradient_norm=norm.item(),
                    )
                ),
                flush=True,
            )
        milestone = (step + 1) % run.interval == 0 or step + 1 == run.steps
        if milestone:
            increment = torch.tensor(
                [local_pairs, local_sequences], dtype=torch.int64, device=device
            )
            dist.all_reduce(increment)
            pairs = base_pairs + int(increment[0].item())
            sequences = base_sequences + int(increment[1].item())
            dist.barrier()
            if rank == 0:
                validation = {
                    name: validate(backbone, draft, *val_sets[name], run, device)
                    for name in val_sets
                }
                save(
                    work / "latest.pt",
                    draft,
                    optimizer,
                    step + 1,
                    run,
                    pairs,
                    sequences,
                )
                with (work / "metrics.jsonl").open("a") as stream:
                    stream.write(
                        json.dumps(dict(step=step + 1, validation=validation)) + "\n"
                    )
                print(
                    json.dumps(dict(step=step + 1, validation=validation)), flush=True
                )
            dist.barrier()
        if time.monotonic() - initial > run.timeout_hours * 3600:
            raise TimeoutError(f"Drafting exceeded the {run.timeout_hours}-hour cap")

    increment = torch.tensor(
        [local_pairs, local_sequences], dtype=torch.int64, device=device
    )
    dist.all_reduce(increment)
    pairs = base_pairs + int(increment[0].item())
    sequences = base_sequences + int(increment[1].item())
    dist.barrier()
    if rank == 0:
        if not torch.equal(fingerprint(backbone), pristine):
            raise RuntimeError("Backbone changed during training")
        if not (work / "final.pt").exists():
            save(work / "final.pt", draft, optimizer, run.steps, run, pairs, sequences)
        heldout = {
            name: validate(backbone, draft, *test_sets[name], run, device)
            for name in test_sets
        }
        write_json(work / "heldout.json", dict(run=identity(run), step=run.steps, sets=heldout))
        write_json(
            work / "trained.json",
            dict(
                run=identity(run),
                name=run.name,
                sanity=report,
                heldout=heldout,
                seconds=stats(times),
                trainable=sum(parameter.numel() for parameter in trainable),
                pairs=pairs,
                sequences=sequences,
                epochs=(run.steps * run.batch) / len(rows),
            ),
        )
    dist.barrier()
    dist.destroy_process_group()
