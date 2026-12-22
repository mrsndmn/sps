"""Instruction tuning of the from-scratch XL models: assistant-masked CE on packed chat rows."""
import contextlib
import json
import math
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from data.chat_template import template_digest
from experiments.xl_chat_train import ChatSftTrain
from modeling.models.sps.core import SPSModelBase
from workloads.adaptation.qwen_slot_orthrus import roles, stats
from workloads.adaptation.sps_xl_draft import load_backbone
from workloads.evaluation.paper_benchmarks import digest, write_json

CORPUS_FILES = ("train.bin", "train.mask.bin", "val.bin", "val.mask.bin")


def masked_rows(data_dir, split, context):
    tokens = np.memmap(data_dir / f"{split}.bin", mode="r", dtype=np.uint16)
    mask = np.memmap(data_dir / f"{split}.mask.bin", mode="r", dtype=np.uint8)
    if len(tokens) != len(mask) or len(tokens) % context:
        raise ValueError(f"Unexpected {split} corpus lengths")
    return tokens.reshape(-1, context), mask.reshape(-1, context)


def corpus(data_dir, run):
    """Train and validation rows with the digests and template of the manifest verified."""
    manifest = json.loads((data_dir / "manifest.json").read_text())
    if manifest["template_digest"] != template_digest():
        raise ValueError("The corpus was rendered with another chat template")
    if manifest["context"] != run.context:
        raise ValueError("The corpus context does not match the run")
    for name in CORPUS_FILES:
        if digest(data_dir / name) != manifest["sha256"][name]:
            raise ValueError(f"Digest mismatch for {name}")
    train = masked_rows(data_dir, "train", run.context)
    validation = masked_rows(data_dir, "val", run.context)
    sha = {name: manifest["sha256"][name] for name in CORPUS_FILES}
    return train, validation, sha


def forward_logits(backbone, tokens):
    """Next-token logits (B, T-1, V) of the text positions of either architecture."""
    if isinstance(backbone, SPSModelBase):
        _, _, documents = backbone._expand_real_and_document_idx(tokens)
        final = backbone.forward_hidden_states(
            backbone.add_predict_tokens(tokens), documents_idx_Bx2T=documents
        )
        hidden = final[:, 1::2]
    else:
        hidden = backbone.forward_hidden_states(tokens, torch.zeros_like(tokens))[0]
    return backbone.lm_head(hidden[:, :-1])


class ChatModel(nn.Module):
    """The compiled unit: the backbone's logits, so the masked CE stays outside the graph."""

    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    def forward(self, tokens):
        return forward_logits(self.backbone, tokens)


def masked_ce(logits, tokens, mask):
    """Summed CE and count over the assistant targets of the batch."""
    selected = mask[:, 1:].bool()
    ce = F.cross_entropy(logits[selected].float(), tokens[:, 1:][selected], reduction="sum")
    return ce, int(selected.sum())


def to_device(rows, masks, device):
    tokens = torch.tensor(np.asarray(rows).astype(np.int64), device=device)
    mask = torch.tensor(np.asarray(masks).astype(np.int64), device=device)
    return tokens, mask


def evaluate(net, tokens, mask, micro, device, rank, world):
    """Masked NLL over validation rows; every rank scores its share of the micro-batches."""
    sums = torch.zeros(2, dtype=torch.float64, device=device)
    net.eval()
    with torch.no_grad():
        for start in range(rank * micro, len(tokens), world * micro):
            batch, masks = to_device(tokens[start : start + micro], mask[start : start + micro], device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = net(batch)
            ce, count = masked_ce(logits, batch, masks)
            sums += torch.tensor([ce.double(), count], dtype=torch.float64, device=device)
    dist.all_reduce(sums)
    net.train()
    return dict(nll=float(sums[0] / sums[1].clamp(min=1)), tokens=int(sums[1]))


def schedule(optimizer, warmup_steps, steps, min_ratio):
    """Linear warmup, then cosine from 1 to `min_ratio`."""

    def factor(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, steps - warmup_steps)
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def epoch_order(rows, epoch, seed):
    return np.random.default_rng(seed + epoch).permutation(rows)


def canonical(recipe):
    """The recipe as JSON sees it: tuples become lists, so a written probe compares equal."""
    return json.loads(json.dumps(recipe))


def check_probe(run):
    """The train phase opens only after a probe of the same recipe, template and corpus."""
    probe = json.loads((run.root / "sft" / run.arm / "probe" / "probe.json").read_text())
    if probe["recipe"] != canonical(run.recipe()) or probe["template_digest"] != template_digest():
        raise RuntimeError("The probe ran with another recipe or template")
    if probe["data_sha256"] != {name: digest(run.data_dir / name) for name in CORPUS_FILES}:
        raise RuntimeError("The probe ran on another corpus")
    return probe


def save(path, backbone, spec, run, step, data_sha, checkpoint_sha, optimizer=None, bf16=False):
    """A pretraining-format checkpoint (config spec and bare model keys) plus its provenance."""
    model = {
        name: value.detach().to("cpu", torch.bfloat16 if bf16 else torch.float32)
        for name, value in backbone.state_dict().items()
    }
    payload = dict(
        config=spec, model=model, step=step, arm=run.arm, family="xl-chat-train", recipe=run.recipe(),
        template_digest=template_digest(), data_sha256=data_sha, checkpoint_sha256=checkpoint_sha,
    )
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    torch.save(payload, path)


def train(run: ChatSftTrain, work):
    rank, local, world = roles()
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    dist.init_process_group("nccl", timeout=timedelta(hours=1))
    if (dist.get_rank(), dist.get_world_size()) != (rank, world):
        raise ValueError("Unexpected process topology")
    if world != run.gpus * run.nodes:
        raise ValueError("Unexpected batch topology")
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    (tokens, mask), (val_tokens, val_mask), data_sha = corpus(run.data_dir, run)
    if run.phase == "train" and rank == 0:
        check_probe(run)
    dist.barrier()
    steps_per_epoch = len(tokens) // run.batch
    if steps_per_epoch == 0:
        raise ValueError(f"The corpus has {len(tokens)} rows, fewer than one batch of {run.batch}")
    steps = run.probe_steps if run.phase == "probe" else run.epochs * steps_per_epoch
    if steps < run.probe_steps:
        raise ValueError("The corpus has fewer rows than the probe needs")

    spec = torch.load(run.checkpoint, map_location="cpu", mmap=True, weights_only=False)["config"]
    backbone = load_backbone(run.checkpoint, device).requires_grad_(True).train()
    checkpoint_sha = digest(run.checkpoint)
    net = torch.compile(ChatModel(backbone)) if run.compile else ChatModel(backbone)
    ddp = DDP(net, device_ids=[local], broadcast_buffers=False)
    optimizer = backbone.configure_optimizers(run.decay, run.lr, run.betas, device.type)
    scheduler = schedule(optimizer, round(run.warmup * steps), steps, run.min_lr_ratio)
    per_rank = run.batch // world
    micros = per_rank // run.micro
    base = evaluate(ddp.module, val_tokens, val_mask, run.micro, device, rank, world)
    if rank == 0:
        print(json.dumps(dict(step=0, validation=base)), flush=True)

    times, began_all = [], time.monotonic()
    for step in range(steps):
        order = epoch_order(len(tokens), step // steps_per_epoch, run.seed)
        first = (step % steps_per_epoch) * run.batch + rank * per_rank
        rows = order[first : first + per_rank]
        batch, masks = to_device(tokens[rows], mask[rows], device)
        denominator = masks[:, 1:].sum().double()
        dist.all_reduce(denominator)
        if denominator == 0:
            raise RuntimeError("No assistant tokens in the batch")
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        began = time.monotonic()
        loss_sum = torch.zeros((), dtype=torch.float32, device=device)
        for index in range(micros):
            part = slice(index * run.micro, (index + 1) * run.micro)
            sync = index == micros - 1
            with contextlib.nullcontext() if sync else ddp.no_sync(), torch.autocast("cuda", dtype=torch.bfloat16):
                logits = ddp(batch[part])
                ce, _ = masked_ce(logits, batch[part], masks[part])
                (ce * (world / denominator)).backward()
            loss_sum += ce.detach()
        dist.all_reduce(loss_sum)
        norm = torch.nn.utils.clip_grad_norm_(backbone.parameters(), run.clip)
        if not torch.isfinite(norm):
            raise RuntimeError("Nonfinite gradient")
        optimizer.step()
        scheduler.step()
        torch.cuda.synchronize()
        times.append(time.monotonic() - began)
        if rank == 0:
            print(json.dumps(dict(step=step + 1, loss=float(loss_sum / denominator), lr=scheduler.get_last_lr()[0], gradient_norm=float(norm), seconds=times[-1])), flush=True)
        milestone = (step + 1) % run.interval == 0 and step + 1 < steps
        if run.phase == "train" and (milestone or step + 1 == steps):
            dist.barrier()
            validation = evaluate(ddp.module, val_tokens, val_mask, run.micro, device, rank, world)
            if rank == 0:
                with (work / "metrics.jsonl").open("a") as stream:
                    stream.write(json.dumps(dict(step=step + 1, validation=validation, train_loss=float(loss_sum / denominator), lr=scheduler.get_last_lr()[0])) + "\n")
                if milestone:
                    save(work / f"step-{step + 1:06d}.pt", backbone, spec, run, step + 1, data_sha, checkpoint_sha, bf16=True)
                print(json.dumps(dict(step=step + 1, validation=validation)), flush=True)
            dist.barrier()
        if time.monotonic() - began_all > run.timeout_hours * 3600:
            raise TimeoutError(f"Training exceeded the {run.timeout_hours}-hour cap")

    result = dict(
        step=steps, base_validation=base, world=world, rows=len(tokens), steps_per_epoch=steps_per_epoch,
        recipe=run.recipe(), template_digest=template_digest(), data_sha256=data_sha, checkpoint_sha256=checkpoint_sha,
        seconds=stats(times), peak_memory_gib=torch.cuda.max_memory_allocated(device) / 2**30,
        trainable=sum(parameter.numel() for parameter in backbone.parameters()),
    )
    if run.phase == "train":
        validation = evaluate(ddp.module, val_tokens, val_mask, run.micro, device, rank, world)
        result["validation"] = validation
        result["success"] = validation["nll"] < base["nll"]
    if rank == 0:
        if run.phase == "train":
            save(work / "final.pt", backbone, spec, run, steps, data_sha, checkpoint_sha, optimizer=optimizer)
            write_json(work / "trained.json", result)
        else:
            write_json(work / "probe.json", result)
    dist.barrier()
    dist.destroy_process_group()
