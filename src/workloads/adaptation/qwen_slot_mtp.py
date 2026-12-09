"""Staged MTP adaptation on the trained Qwen3 slot projection arms."""

import contextlib
import json
import os
import time

import numpy as np
import torch
import torch.distributed as dist
from safetensors import safe_open
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AutoModelForCausalLM

from experiments.qwen_slot_mtp import SlotMTPRun
from modeling.models.sps.pretrained import PretrainedSPS
from modeling.models.sps.slot import attach_slot_projections
from workloads.adaptation.qwen_slot import dataset, export
from workloads.evaluation.paper_benchmarks import digest, write_json
from workloads.serving.vllm_sps_model import QwenSPSMTP, horizon_targets
from training.checkpoint_files import link_alias


def load_slot_model(run: SlotMTPRun, device):
    base = AutoModelForCausalLM.from_pretrained(
        run.snapshot, attn_implementation="sdpa", dtype=torch.float32
    )
    model = PretrainedSPS(base)
    attach_slot_projections(model, run.mode, width=run.horizons + 1)
    names = ["q_proj"] if run.mode == "q_sps" else ["q_proj", "k_proj", "v_proj"]
    with safe_open(run.parent_export / "slot.safetensors", framework="pt") as f:
        model.prediction.data.copy_(
            f.get_tensor("sps_prediction_embeddings")[0].float()
        )
        for index, layer in enumerate(model.backbone.model.layers):
            packed = f.get_tensor(f"slot_weights.{index}.weight").float()
            offset = 0
            for name in names:
                slot = getattr(layer.self_attn, name).slot
                slot.weight.data.copy_(packed[offset : offset + slot.out_features])
                offset += slot.out_features
    return model.to(device)


def labels_for(row, device, horizons):
    tokens = torch.tensor(row.astype("int64"), device=device)[None]
    mask = torch.ones_like(tokens)
    return tokens[:, :-1], horizon_targets(tokens, mask, horizons)


@torch.no_grad()
def horizon_quality(model, rows, run, device):
    model.eval()
    sums = torch.zeros((run.horizons, 3), dtype=torch.float64, device=device)
    for row in rows:
        inputs, labels = labels_for(row, device, run.horizons)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(inputs).logits.float()
        for h in range(run.horizons):
            target = labels[:, :, h]
            valid = target != -100
            prediction = logits[:, :, h]
            sums[h, 0] += torch.nn.functional.cross_entropy(
                prediction.reshape(-1, prediction.shape[-1]),
                target.reshape(-1),
                ignore_index=-100,
                reduction="sum",
            )
            sums[h, 1] += ((prediction.argmax(-1) == target) & valid).sum()
            sums[h, 2] += valid.sum()
    model.train()
    return [
        dict(
            horizon=h + 1,
            count=int(count),
            nll=nll / count if count else None,
            accuracy=correct / count if count else None,
        )
        for h, (nll, correct, count) in enumerate(sums.cpu().tolist())
    ]


@torch.no_grad()
def parent_parity(mtp, reference, device):
    """Slot-0 predictions of the wrapped model must match the published parent."""
    prompt = reference["prompt"]
    ids = torch.tensor([prompt], device=device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = mtp(ids).logits.float().log_softmax(-1)[:, :, 0]
        second = (
            mtp(torch.tensor([prompt + [reference["first"]]], device=device))
            .logits[:, -1, 0]
            .float()
            .log_softmax(-1)[0]
        )
    prompt_lp = logits[0, :-1].gather(1, ids[0, 1:, None]).flatten().tolist()
    first = int(logits[0, -1].argmax())
    torch.testing.assert_close(
        torch.tensor(prompt_lp),
        torch.tensor(reference["prompt_lp"]),
        atol=0.25,
        rtol=0.01,
    )
    if first != reference["first"]:
        raise RuntimeError(
            f"Different first greedy token on parity prompt: {first} versus {reference['first']}"
        )
    torch.testing.assert_close(
        logits[0, -1].cpu(), reference["first_logprobs"].float(), atol=0.25, rtol=0.01
    )
    torch.testing.assert_close(
        second.cpu(), reference["second_logprobs"].float(), atol=0.25, rtol=0.01
    )
    return dict(prompt=prompt, prompt_lp=prompt_lp, first=first)


def optimizer_for(model, run, frozen):
    # The backbone stays frozen for the entire run so real-token logits remain
    # the base model's exactly (single-copy drafter+verifier serving). The SPS
    # side is what the second stage trains: prediction, slot projections and
    # the horizon embeddings.
    model.set_stage(True)
    if not frozen:
        model.embedding_only = False
        model.prediction.requires_grad_(True)
        names = ["q_proj"] if run.mode == "q_sps" else ["q_proj", "k_proj", "v_proj"]
        for layer in model.backbone.model.layers:
            for name in names:
                getattr(layer.self_attn, name).slot.requires_grad_(True)
    return torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=run.embed_lr if frozen else run.sps_lr,
        betas=run.betas,
        weight_decay=0.0 if frozen else run.decay,
    )


def restore_optimizer(optimizer, state):
    keys = ("lr", "betas", "weight_decay", "eps")
    expected = [tuple(group[key] for key in keys) for group in optimizer.param_groups]
    recorded = [tuple(group[key] for key in keys) for group in state["param_groups"]]
    if recorded != expected:
        raise RuntimeError("Resume optimizer settings differ from the configured run")
    optimizer.load_state_dict(state)


def matches_training_input(state, run, steps, transition):
    return (
        state.get("mode") == run.mode
        and state.get("horizons") == run.horizons
        and state.get("recipe") == "frozen-backbone-sps"
        and state.get("training_steps") == steps
        and state.get("stage_steps") == transition
        and state.get("global_batch") == run.batch
        and state.get("context") == run.context
        and state.get("parent") == run.parent_shas[run.mode]
        and state.get("data") == run.train_sha
    )


def matches_schedule(state, steps, transition):
    step = state["step"]
    return 0 < step <= steps and state["frozen"] == (step <= transition)


def pristine_real_path(model):
    """Real-path parameters (backbone minus slot copies) of a freshly loaded model."""
    return {
        name: parameter.detach().cpu().clone()
        for name, parameter in model.named_parameters()
        if name.startswith("backbone.") and ".slot." not in name
    }


def real_path_drift(model, pristine):
    """Real-path parameters that differ from a pristine baseline."""
    return [
        name
        for name, parameter in model.named_parameters()
        if name.startswith("backbone.")
        and ".slot." not in name
        and not torch.equal(parameter.detach().cpu(), pristine[name])
    ]


@torch.no_grad()
def validation(model, rows, run, device):
    model.eval()
    total = 0.0
    count = 0
    for row in rows:
        tokens, labels = labels_for(row, device, run.horizons)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, n = model(tokens, targets=labels)
        total += loss.item()
        count += n
    model.train()
    return total / count


def train(run: SlotMTPRun, work):
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("nccl")
    world = dist.get_world_size()
    if world != run.gpus or run.batch % run.gpus:
        raise ValueError("Unexpected batch topology")
    torch.manual_seed(run.seed)
    if rank == 0:
        if digest(run.parent_export / "slot.safetensors") != run.parent_shas[run.mode]:
            raise ValueError("Parent slot export checksum mismatch")
        rows = dataset(run, "train")
    dist.barrier()
    if rank:
        rows = np.memmap(run.data / "train.bin", mode="r", dtype=np.uint32).reshape(
            -1, run.context + 1
        )
    if run.steps * run.batch > len(rows):
        raise ValueError("Training range exceeds corpus")
    probe = run.phase == "probe"
    steps = run.steps
    transition = steps // 2 if probe else run.stage_steps
    val_rows = dataset(run, "val")[: run.val_rows]
    model = load_slot_model(run, device).eval()
    reference = torch.load(
        run.parent_export.parent / "reference.pt", weights_only=True, map_location="cpu"
    )
    # Exact eager parity uses the dense SDPA mask; training then switches kernels.
    sdpa = QwenSPSMTP(model, run.horizons, backend="sdpa").to(device).eval()
    with torch.no_grad():
        parity = parent_parity(sdpa, reference, device)
        flex = QwenSPSMTP(model, run.horizons, backend=run.backend).to(device).eval()
        ids = torch.tensor([reference["prompt"]], device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            flex_first = int(flex(ids).logits[:, -1, 0].argmax())
        if flex_first != reference["first"]:
            raise RuntimeError(
                f"Flex backend first token {flex_first} differs from parent {reference['first']}"
            )
    del sdpa
    mtp = flex
    # Pristine real-path weights as loaded from the parent checkpoint. The
    # baseline must predate any resume load so checkpoints are audited against
    # the base model rather than against themselves.
    pristine = pristine_real_path(mtp) if rank == 0 and not probe else None
    start = 0
    best = float("inf")
    state = None
    if not probe and (work / "latest.pt").exists():
        state = torch.load(
            work / "latest.pt", map_location="cpu", mmap=True, weights_only=False
        )
        if not matches_training_input(
            state, run, steps, transition
        ) or not matches_schedule(state, steps, transition):
            raise RuntimeError("Resume provenance mismatch")
        mtp.load_state_dict(state["model"])
        start, best = state["step"], state["best"]
    if pristine is not None:
        drifted = real_path_drift(mtp, pristine)
        if drifted:
            raise RuntimeError(
                f"Checkpoint real path differs from the base model: {drifted[:3]}"
            )
    frozen = start < transition
    optimizer = optimizer_for(mtp, run, frozen)
    if state is not None and state["frozen"] == frozen:
        restore_optimizer(optimizer, state["optimizer"])
    state = None
    trainable = {n for n, p in mtp.named_parameters() if p.requires_grad}
    expected = (
        {"new_embeddings"}
        if frozen
        else {"prediction", "new_embeddings"}
        | {n for n, _ in mtp.named_parameters() if ".slot." in n}
    )
    if trainable != expected:
        raise RuntimeError(
            "Unexpected trainable parameters: "
            f"extra {trainable - expected}, missing {expected - trainable}"
        )
    if rank == 0 and not probe and start == 0:
        with torch.no_grad():
            write_json(
                work / "quality-before.json",
                horizon_quality(mtp, dataset(run, "test"), run, device),
            )
    ddp = DDP(mtp, device_ids=[rank], broadcast_buffers=False)
    accumulation = run.batch // world
    times = {"embedding": [], "full": []}
    initial = time.monotonic()

    def save(path, step):
        temporary = path.with_suffix(".tmp")
        torch.save(
            dict(
                model=mtp.state_dict(),
                optimizer=optimizer.state_dict(),
                step=step,
                best=best,
                frozen=frozen,
                mode=run.mode,
                recipe="frozen-backbone-sps",
                horizons=run.horizons,
                training_steps=steps,
                stage_steps=transition,
                global_batch=run.batch,
                context=run.context,
                parent=run.parent_shas[run.mode],
                data=run.train_sha,
            ),
            temporary,
        )
        temporary.replace(path)

    for step in range(start, steps):
        if step == transition:
            del ddp
            frozen = False
            optimizer = optimizer_for(mtp, run, frozen)
            ddp = DDP(mtp, device_ids=[rank], broadcast_buffers=False)
            best = float("inf")
        optimizer.zero_grad(set_to_none=True)
        batch = [
            labels_for(rows[step * run.batch + j * world + rank], device, run.horizons)
            for j in range(accumulation)
        ]
        denominator = sum(
            int((labels[:, :, 1:] != -100).sum())
            if frozen
            else int((labels != -100).sum())
            for _, labels in batch
        )
        denominator = torch.tensor(denominator, dtype=torch.float64, device=device)
        dist.all_reduce(denominator)
        if denominator <= 0:
            raise RuntimeError("No supervised horizon targets")
        torch.cuda.synchronize()
        began = time.monotonic()
        for j, (tokens, labels) in enumerate(batch):
            sync = contextlib.nullcontext() if j == accumulation - 1 else ddp.no_sync()
            with sync, torch.autocast("cuda", dtype=torch.bfloat16):
                loss, _ = ddp(tokens, targets=labels)
                (loss * (world / denominator)).backward()
        norm = torch.nn.utils.clip_grad_norm_(
            [p for p in mtp.parameters() if p.requires_grad], run.clip
        )
        if not torch.isfinite(norm):
            raise RuntimeError("Nonfinite MTP gradient")
        optimizer.step()
        torch.cuda.synchronize()
        elapsed = time.monotonic() - began
        phase = "embedding" if frozen else "full"
        # Exclude first compilation/initialization update of each phase.
        if step not in {0, transition}:
            times[phase].append(elapsed)
        if rank == 0:
            print(
                json.dumps(
                    dict(
                        step=step + 1,
                        phase=phase,
                        seconds=elapsed,
                        gradient_norm=norm.item(),
                    )
                ),
                flush=True,
            )
        milestone = (step + 1) % run.interval == 0 or step + 1 in {transition, steps}
        if milestone and not probe:
            dist.barrier()
            if rank == 0:
                score = validation(mtp, val_rows, run, device)
                if score < best:
                    best = score
                save(work / ("final.pt" if step + 1 == steps else "latest.pt"), step + 1)
                with (work / "metrics.jsonl").open("a") as stream:
                    stream.write(
                        json.dumps(
                            dict(step=step + 1, val_horizon_ce=score, frozen=frozen)
                        )
                        + "\n"
                    )
            dist.barrier()
        if time.monotonic() - initial > run.timeout_hours * 3600:
            raise TimeoutError(f"MTP adaptation exceeded the {run.timeout_hours}-hour cap")
    dist.barrier()
    if probe:
        measured = torch.tensor(
            [max(times[key], default=0.0) for key in times], device=device
        )
        dist.all_reduce(measured, op=dist.ReduceOp.MAX)
        if rank == 0:
            write_json(
                work / "probe.json",
                dict(
                    horizons=run.horizons,
                    global_batch=run.batch,
                    num_gpus=world,
                    context=run.context,
                    backend=run.backend,
                    embedding=measured[0].item(),
                    full=measured[1].item(),
                    peak_memory_bytes=torch.cuda.max_memory_allocated(device),
                    parity=parity,
                ),
            )
    elif rank == 0:
        drifted = real_path_drift(mtp, pristine)
        if drifted:
            raise RuntimeError(f"Real path drifted during MTP adaptation: {drifted[:3]}")
        if not (work / "final.pt").exists():
            # A resume at the last step skips the milestone that writes final.pt.
            save(work / "final.pt", steps)
        link_alias(work / "final.pt", work / "latest.pt")
        with torch.no_grad():
            heldout = horizon_quality(mtp, dataset(run, "test"), run, device)
        write_json(work / "heldout.json", heldout)
        embeddings = torch.cat((model.prediction[None], mtp.new_embeddings))
        export(
            model,
            run,
            work / "model",
            embeddings=embeddings,
            sps_horizons=run.horizons,
        )
        write_json(
            work / "trained.json",
            dict(
                mode=run.mode,
                horizons=run.horizons,
                steps=steps,
                stage_steps=transition,
                parent=run.parent_shas[run.mode],
                data=run.train_sha,
                frozen_backbone=True,
                export=str(work / "model"),
                export_sha=digest(work / "model" / "slot.safetensors"),
            ),
        )
    dist.barrier()
    dist.destroy_process_group()
