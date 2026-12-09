"""Assistant-masked staged MTP adaptation with one Qwen backbone."""
from orchestration.named.publication import work_path, public_path

import argparse
import contextlib
import json
import os
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from experiments.launch import run_filter
from experiments import instruct_config as source
from workloads.serving import vllm_sps_common as common
from experiments import vllm_sps_config as c
from orchestration.mlspace_launch import store_json
from workloads.serving.vllm_sps_model import horizon_targets
from training.checkpoint_files import milestone_names, write_milestone


def labels_for(row, device):
    # Fixed physical shape prevents recompiling FlexAttention per dialog length.
    padding = source.family_config.CONTEXT - len(row["input_ids"])
    if padding < 0:
        raise ValueError("Instruction row exceeds the pinned training context")
    tokens = torch.tensor(row["input_ids"] + [0] * padding, device=device)[None]
    mask = torch.tensor(row["loss_mask"] + [0] * padding, device=device)[None]
    return tokens[:, :-1], horizon_targets(tokens, mask, c.family_config.HORIZONS)


@torch.no_grad()
def validation(model, rows, device):
    model.eval()
    total = 0.0
    count = 0
    for row in rows:
        tokens, labels = labels_for(row, device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, n = model(tokens, targets=labels)
        total += loss.item()
        count += n
    model.train()
    return total / count


def optimizer_for(model, frozen):
    model.set_stage(frozen)
    if not frozen:
        model.backbone.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    return torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=source.family_config.EMBED_LR if frozen else source.family_config.FULL_LR,
        betas=source.family_config.BETAS,
        weight_decay=0.0 if frozen else source.family_config.WEIGHT_DECAY,
    )


def matches_schedule(state, steps, transition):
    schedule = dict(common.training_schedule(), training_steps=steps, stage_steps=transition)
    step = state["step"]
    return (
        0 < step <= steps
        and state["frozen"] == (step <= transition)
        and schedule == common.recorded_schedule(state)
    )


def restore_optimizer(optimizer, state):
    keys = ("lr", "betas", "weight_decay", "eps")
    expected = [tuple(group[key] for key in keys) for group in optimizer.param_groups]
    recorded = [tuple(group[key] for key in keys) for group in state["param_groups"]]
    if recorded != expected:
        raise RuntimeError("Resume optimizer settings differ from the configured run")
    optimizer.load_state_dict(state)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", action="store_true")
    configs = run_filter(parser, c.collect_experiments("train"))
    args = parser.parse_args()
    exp = configs[args.filter]
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local = int(os.environ["LOCAL_RANK"])
    if world != exp.num_gpus or c.family_config.GLOBAL_BATCH % world:
        raise ValueError("Unexpected training allocation")
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    dist.init_process_group("nccl")
    torch.manual_seed(c.family_config.SEED)
    data = common.data("train")
    heldout = common.data("val")[: c.family_config.VAL_ROWS]
    if not {x["mode"] for x in heldout} == {"thinking", "nonthinking"}:
        raise RuntimeError("Validation must contain both generation modes")
    steps = c.family_config.PROBE_STEPS if args.probe else c.family_config.TRAIN_STEPS
    transition = steps // 2 if args.probe else c.family_config.STAGE_STEPS
    if len(data) < steps * c.family_config.GLOBAL_BATCH:
        raise RuntimeError("Insufficient instruction training data")
    root = work_path(exp.output("probe" if args.probe else "train"))
    root.mkdir(parents=True, exist_ok=True)
    model = common.load_model(device)
    start = 0
    best = float("inf")
    state = None
    if not args.probe and (root / "latest.pt").exists():
        state = torch.load(
            root / "latest.pt", map_location="cpu", mmap=True, weights_only=False
        )
        if not common.matches_training_input(state) or not matches_schedule(state, steps, transition):
            raise RuntimeError("Resume provenance mismatch")
        model.load_state_dict(state["model"])
        start, best = state["step"], state["best"]
    frozen = start < transition
    optimizer = optimizer_for(model, frozen)
    if state is not None and state["frozen"] == frozen:
        restore_optimizer(optimizer, state["optimizer"])
    state = None
    ddp = DDP(model, device_ids=[local], broadcast_buffers=False)
    accumulation = c.family_config.GLOBAL_BATCH // world
    times = {"embedding": [], "full": []}

    def save(names, step):
        write_milestone(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "step": step,
                "training_steps": steps,
                "stage_steps": transition,
                "global_batch": c.family_config.GLOBAL_BATCH,
                "best": best,
                "frozen": frozen,
                "parent": str(c.family_config.PARENT),
                "horizons": c.family_config.HORIZONS,
                "source": c.family_config.MODEL,
                "revision": c.family_config.REVISION,
            },
            root,
            names,
        )

    for step in range(start, steps):
        if step == transition:
            del ddp
            frozen = False
            optimizer = optimizer_for(model, frozen)
            ddp = DDP(model, device_ids=[local], broadcast_buffers=False)
            best = float("inf")
        optimizer.zero_grad(set_to_none=True)
        batch = [
            labels_for(data[step * c.family_config.GLOBAL_BATCH + j * world + rank], device)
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
            [p for p in model.parameters() if p.requires_grad], source.family_config.CLIP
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
                    {
                        "step": step + 1,
                        "phase": phase,
                        "seconds": elapsed,
                        "gradient_norm": norm.item(),
                    }
                ),
                flush=True,
            )
        milestone = (step + 1) % c.family_config.CHECKPOINT_INTERVAL == 0 or step + 1 in {
            transition,
            steps,
        }
        if milestone and not args.probe:
            dist.barrier()
            if rank == 0:
                score = validation(model, heldout, device)
                improved = score < best
                if improved:
                    best = score
                save(milestone_names(step + 1, improved, frozen, steps=steps), step + 1)
                with (root / "metrics.jsonl").open("a") as stream:
                    stream.write(
                        json.dumps(
                            {
                                "step": step + 1,
                                "val_horizon_ce": score,
                                "frozen": frozen,
                            }
                        )
                        + "\n"
                    )
            dist.barrier()
    if args.probe:
        measured = torch.tensor(
            [max(times[k], default=0.0) for k in times], device=device
        )
        dist.all_reduce(measured, op=dist.ReduceOp.MAX)
        if rank == 0:
            probe = {
                **common.probe_workload(world),
                "embedding": measured[0].item(),
                "full": measured[1].item(),
                "peak_memory_bytes": torch.cuda.max_memory_allocated(device),
            }
            store_json(root / "probe.json", probe)
    elif rank == 0:
        if not (root / "final.pt").exists():
            # A resume at the last step skips the milestone that writes final.pt.
            save(["final.pt", "latest.pt"], steps)
        # Export the final checkpoint; ordinary and speculative SPS share it.
        common.export(model, root / "hf")
        store_json(
            root / "trained.json",
            {
                "checkpoint": str(public_path(root / "final.pt")),
                "export": str(public_path(root / "hf")),
                "parent": str(c.family_config.PARENT),
                "parent_sha256": common.file_hash(c.family_config.PARENT),
                "checkpoint_sha256": common.file_hash(root / "final.pt"),
                "steps": steps,
                **common.training_schedule(),
                "horizons": c.family_config.HORIZONS,
            },
        )
    dist.barrier()
    dist.destroy_process_group()
