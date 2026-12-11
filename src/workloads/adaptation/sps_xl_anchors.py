"""Train horizon rows on a frozen pretrained causal or SPS transformer."""

import contextlib
import json
import os
import time
from datetime import timedelta

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from experiments.sps_xl_anchors import DATA_BYTES, DraftProbe
from workloads.adaptation.qwen_slot_orthrus import batch_rows, roles, stats
from workloads.adaptation.slot_anchors import (
    block_kl,
    block_targets,
    cosine_schedule,
    teacher_states,
)
from workloads.adaptation.sps_xl_draft import (
    Draft,
    TwinnedDraft,
    document_starts,
    horizon_metrics,
    load_backbone,
    predicts_from_slots,
    teacher_pass,
)
from workloads.evaluation.paper_benchmarks import write_json


def corpus(run, split):
    """Whole rows of the pretraining corpus, checked against their recorded size."""
    path = run.data / f"{split}.bin"
    if path.stat().st_size != dict(zip(DATA_BYTES, run.data_bytes, strict=True))[split]:
        raise ValueError(f"Unexpected {split} corpus size")
    tokens = np.memmap(path, mode="r", dtype=np.uint16)
    # The stream is not padded to a row, so its last partial row is dropped.
    return tokens[: (len(tokens) // run.context) * run.context].reshape(-1, run.context)


def verify_data(run):
    for split in DATA_BYTES:
        corpus(run, split)
    if not run.checkpoint.is_file():
        raise ValueError(f"Missing backbone checkpoint {run.checkpoint}")


def microbatch(rows, index, run, device, eos):
    """One row, its sampled anchors and the pairs that stay inside one document."""
    tokens = torch.tensor(rows[index % len(rows)].astype("int64"), device=device)[None]
    position = torch.arange(run.context, device=device)
    ends = tokens == eos
    # A position qualifies when it is not a document end and every horizon
    # still fits into the row; a pair is then scored when its whole gap, the
    # predicted token included, lies in the anchor's document.
    allowed = ~ends[:, :-1] & (position[None, :-1] <= run.context - 1 - run.horizons)
    generator = torch.Generator(device=device)
    generator.manual_seed((run.seed + 1_000_003 * index) % 2**63)
    keys = torch.rand(allowed.shape, generator=generator, device=device)
    anchors = torch.where(allowed, keys, 2.0).topk(run.anchors, dim=1, largest=False).indices
    starts = document_starts(tokens, anchors, eos)
    teacher, valid = block_targets(tokens, (~ends).long(), anchors, run.horizons)
    labels = torch.gather(tokens, 1, (teacher + 1).flatten(1)).reshape_as(teacher)
    positions = (anchors[:, :, None] + torch.arange(run.horizons, device=device)).reshape(
        1, -1
    )
    return tokens, anchors, starts, positions, teacher, valid, labels


def join(micro):
    """Several micro-batches as one batch."""
    return tuple(torch.cat([item[part] for item in micro]) for part in range(len(micro[0])))


def initial_embedding(backbone, run):
    """Horizon embeddings start from the mean token, or from the pretrained slot."""
    table = backbone.transformer.wte.weight.detach().float()
    if predicts_from_slots(backbone):
        return table[backbone.config.predict_token_id].repeat(run.horizons, 1)
    return table.mean(0).repeat(run.horizons, 1)


def build_draft(backbone, run):
    """The drafter of a cell: projection copies, plus output projection copies for `qkvon`."""
    kind = {"qkv": Draft, "qkvon": TwinnedDraft}[run.trainable]
    return kind(backbone, run.horizons, initial_embedding(backbone, run))


def check_trainable(draft):
    """Fail unless only the embeddings and the draft's projection copies train.

    The backbone is not the draft's own parameters; `train` freezes it separately.
    """
    expected = {"embeddings"} | {
        f"{name}.{index}.weight"
        for name in draft.trained
        for index in range(len(getattr(draft, name)))
    }
    own = {
        n
        for n, p in draft.named_parameters()
        if p.requires_grad and not n.startswith("backbone.")
    }
    if own != expected:
        raise RuntimeError("Unexpected trainable parameters")


def fingerprint(backbone):
    return torch.tensor(
        [parameter.detach().double().sum() for parameter in backbone.parameters()],
        device=next(backbone.parameters()).device,
    )


@torch.no_grad()
def sanity(backbone, draft, row, run, device):
    """With copies equal to the frozen weights, a row standing in for the model's
    own row at the anchor must give the model's own prediction there.

    A slot row reads the anchor token and keeps a key of its own. A causal row
    holds its own key in place of the anchor's real key.
    """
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
        _, anchors, _, positions, _, _, _ = microbatch(row[None], 0, run, device, eos)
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
        checkpoint=run.checkpoint.name,
        steps=run.steps,
        batch=run.batch,
        lr=run.lr,
        warmup=run.warmup,
        seed=run.seed,
        horizons=run.horizons,
        anchors=run.anchors,
        context=run.context,
        data=list(run.data_bytes),
    )


def save(path, draft, optimizer, step, run):
    temporary = path.with_suffix(".tmp")
    torch.save(
        dict(
            trainable={name: parameter.detach().cpu() for name, parameter in draft.named_parameters() if parameter.requires_grad},
            optimizer=optimizer.state_dict(),
            step=step,
            run=identity(run),
        ),
        temporary,
    )
    temporary.replace(path)


def restore(path, draft, optimizer, run):
    state = torch.load(path, map_location="cpu", weights_only=True)
    names = dict(draft.named_parameters())
    # The trainable set follows from the cell, so a difference means the cell was
    # redefined after the checkpoint.
    if state["run"] != identity(run) or set(state["trainable"]) != {
        name for name, parameter in names.items() if parameter.requires_grad
    }:
        raise RuntimeError("Resume provenance mismatch")
    with torch.no_grad():
        for name, value in state["trainable"].items():
            names[name].copy_(value)
    optimizer.load_state_dict(state["optimizer"])
    return state["step"]


@torch.no_grad()
def validate(backbone, draft, rows, run, device):
    """KL and agreement against the model's own predictions, and against the text."""
    sums = torch.zeros(run.horizons, 5, dtype=torch.float64, device=device)
    weight = backbone.lm_head.weight
    eos = backbone.config.eos_token_id
    for start in range(0, len(rows), run.group):
        tokens, anchors, starts, positions, teacher, valid, labels = join(
            [
                microbatch(rows, index, run, device, eos)
                for index in range(start, min(len(rows), start + run.group))
            ]
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            real, final = teacher_pass(backbone, tokens)
            hidden = draft(positions, anchors, starts, real)
            sums += horizon_metrics(
                hidden, teacher_states(final, teacher), labels, weight, valid, run.chunk
            )
    kl, agreement, text, teacher_text, pairs = sums.cpu().unbind(1)
    total = int(pairs.sum())
    if not total:
        raise ValueError("No valid anchor pairs in the scored rows")
    rates = agreement / pairs.clamp(min=1)
    # Tokens a greedy verifier commits in a round, one plus the accepted drafts.
    rounds = 1 + rates.cumprod(0).sum().item()
    return dict(
        kl=float(kl.sum() / total),
        agreement=float(agreement.sum() / total),
        text_top1=float(text.sum() / total),
        teacher_top1=float(teacher_text.sum() / total),
        tokens_per_round=rounds,
        pairs=total,
        per_horizon=[
            dict(horizon=horizon + 1, pairs=int(count), kl=float(k / count), agreement=float(a / count), text_top1=float(t / count), teacher_top1=float(g / count))
            for horizon, (k, a, t, g, count) in enumerate(zip(kl.tolist(), agreement.tolist(), text.tolist(), teacher_text.tolist(), pairs.tolist(), strict=True))
        ],
    )


def train(run: DraftProbe, work):
    rank, local, world = roles()
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    dist.init_process_group("nccl", timeout=timedelta(hours=1))
    if (dist.get_rank(), dist.get_world_size()) != (rank, world):
        raise ValueError("Unexpected process topology")
    if world != run.gpus or run.batch % run.gpus or run.batch % (world * run.group):
        raise ValueError("Unexpected batch topology")
    accumulation = run.batch // world
    torch.manual_seed(run.seed)
    if rank == 0:
        verify_data(run)
    dist.barrier()
    rows = corpus(run, "train")
    if run.steps * run.batch > len(rows):
        raise ValueError("Training range exceeds corpus")
    val = corpus(run, "val")[: 2 * run.val_rows]
    val_rows, test_rows = val[: run.val_rows], val[run.val_rows :]
    backbone = load_backbone(run.checkpoint, device)
    head = backbone.lm_head.weight
    eos = backbone.config.eos_token_id
    draft = build_draft(backbone, run).to(device)
    probe = run.phase == "probe"
    report = pristine = None
    if rank == 0:
        report = sanity(backbone, draft, rows[0], run, device)
        if report["top1_agreement"] < 0.95:
            raise RuntimeError(f"First-horizon rows do not reproduce the model: {report}")
        if not probe:
            pristine = fingerprint(backbone)
    dist.barrier()
    check_trainable(draft)
    if any(parameter.requires_grad for parameter in backbone.parameters()):
        raise RuntimeError("The backbone must stay frozen")
    trainable = [parameter for parameter in draft.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=run.lr, betas=tuple(run.betas), weight_decay=run.decay)
    scheduler = cosine_schedule(optimizer, round(run.steps * run.warmup), run.steps)
    start = 0
    if not probe and (work / "latest.pt").exists():
        start = restore(work / "latest.pt", draft, optimizer, run)
        for _ in range(start):
            scheduler.step()
    if pristine is not None and not torch.equal(fingerprint(backbone), pristine):
        raise RuntimeError("Backbone differs from its checkpoint after resume")
    ddp = DDP(draft, device_ids=[local], broadcast_buffers=False)
    initial = time.monotonic()
    times, pairs, sequences = [], 0, 0

    for step in range(start, run.steps):
        optimizer.zero_grad(set_to_none=True)
        micro = [
            microbatch(rows, index, run, device, eos)
            for index in batch_rows(run, step, rank, world)
        ]
        supervised = [int(item[5].sum()) for item in micro]
        pairs += sum(supervised)
        sequences += len(micro)
        denominator = torch.tensor(sum(supervised), dtype=torch.float64, device=device)
        dist.all_reduce(denominator)
        if denominator == 0:
            raise RuntimeError("No valid anchor pairs")
        scale = world / denominator.item()
        torch.cuda.synchronize()
        began = time.monotonic()
        summed = torch.zeros((), dtype=torch.float32, device=device)
        for index in range(0, accumulation, run.group):
            tokens, anchors, starts, positions, teacher, valid, _ = join(
                micro[index : index + run.group]
            )
            # The frozen pass is taken per group so that only a few rows of
            # real states are held at a time.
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
            print(json.dumps(dict(step=step + 1, kl=float(summed / denominator), seconds=elapsed, gradient_norm=norm.item())), flush=True)
        milestone = (step + 1) % run.interval == 0 or step + 1 == run.steps
        if milestone and not probe:
            dist.barrier()
            if rank == 0:
                score = validate(backbone, draft, val_rows, run, device)
                save(work / "latest.pt", draft, optimizer, step + 1, run)
                with (work / "metrics.jsonl").open("a") as stream:
                    stream.write(json.dumps(dict(step=step + 1, **score)) + "\n")
                print(json.dumps(dict(step=step + 1, validation=score)), flush=True)
            dist.barrier()
        if time.monotonic() - initial > run.timeout_hours * 3600:
            raise TimeoutError(f"Drafting exceeded the {run.timeout_hours}-hour cap")

    dist.barrier()
    if probe:
        measured = torch.tensor([*stats(times).values(), pairs / max(1, sequences)], device=device)
        dist.all_reduce(measured, op=dist.ReduceOp.MAX)
        if rank == 0:
            # The cell name tells the trainable set apart; the identity is shared
            # with the cell's arm so that the first cells' checkpoints keep resuming.
            write_json(work / "probe.json", dict(run=identity(run), cell=run.name, gpus=world, nodes=run.nodes, sanity=report, seconds=dict(zip(("max", "median"), measured[:2].tolist(), strict=True)), pairs_per_sequence=float(measured[2]), peak_memory_bytes=torch.cuda.max_memory_allocated(device)))
    elif rank == 0:
        if not torch.equal(fingerprint(backbone), pristine):
            raise RuntimeError("Backbone changed during training")
        if not (work / "final.pt").exists():
            save(work / "final.pt", draft, optimizer, run.steps, run)
        heldout = validate(backbone, draft, test_rows, run, device)
        write_json(work / "heldout.json", heldout)
        write_json(
            work / "trained.json",
            dict(
                run=identity(run),
                cell=run.name,
                heldout=heldout,
                seconds=stats(times),
                trainable=sum(parameter.numel() for parameter in trainable),
            ),
        )
    dist.barrier()
    dist.destroy_process_group()
