"""Train isolated SPS projections and export native Qwen plus slot weights."""

from contextlib import nullcontext
from dataclasses import asdict
import json
import os

import numpy as np
import torch
import torch.distributed as dist
from safetensors import safe_open
from safetensors.torch import save_file
from torch.nn.parallel import DistributedDataParallel
from transformers import AutoConfig, AutoModelForCausalLM

from experiments.qwen_adapter_run import family_config as parent
from modeling.models.sps.pretrained import PretrainedSPS
from modeling.models.sps.slot import attach_slot_projections
from workloads.adaptation.ar_sps_common import distillation_loss
from workloads.evaluation.paper_benchmarks import digest, write_json


def load_parent(run):
    base = AutoModelForCausalLM.from_config(
        AutoConfig.from_pretrained(run.snapshot),
        attn_implementation="sdpa",
        torch_dtype=torch.float32,
    )
    model = PretrainedSPS(base)
    state = torch.load(parent.PARENT, weights_only=True, mmap=True, map_location="cpu")
    if (state["revision"], state["step"], state["stage"]) != (
        run.source,
        parent.START,
        True,
    ):
        raise ValueError("Wrong parent checkpoint")
    model.load_state_dict(state["model"])
    return model


def dataset(run, split):
    path = run.data / (split + ".bin")
    expected = run.train_sha if split == "train" else parent.DATA_SHA[split]
    if digest(path) != expected:
        raise ValueError(f"Wrong {split} corpus")
    return np.memmap(path, mode="r", dtype=np.uint32).reshape(-1, run.context + 1)


def objective(model, row, run):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        result = model(row[:, :-1], return_real_logits=True)
        return distillation_loss(
            result.logits,
            result.real_logits,
            row[:, 1:],
            run.kd_weight,
            run.temperature,
        )


@torch.no_grad()
def measure(model, rows, run, device):
    values = []
    for row in rows:
        _, ce, kl = objective(
            model, torch.tensor(row.astype("int64"), device=device)[None], run
        )
        values.append([ce.item(), kl.item()])
    return dict(
        nll=float(np.mean(values, axis=0)[0]),
        kl=float(np.mean(values, axis=0)[1]),
        per_sequence=values,
    )


def export(model, run, folder, *, embeddings=None, sps_horizons=1):
    folder.mkdir(exist_ok=True)
    known = {source.name for source in run.snapshot.iterdir()} | {
        "config.json",
        "slot.safetensors",
        "model.safetensors.index.json",
    }
    if unexpected := {entry.name for entry in folder.iterdir()} - known:
        raise FileExistsError(f"Unexpected files in the export: {sorted(unexpected)}")
    for source in run.snapshot.iterdir():
        if source.name == "config.json":
            continue
        target = folder / source.name
        if target.is_symlink():
            if target.resolve() != source.resolve():
                raise FileExistsError(f"{target} already points at another file")
            continue
        # Only the merged weight map below is ever written here as a regular file.
        if target.exists() and source.name != "model.safetensors.index.json":
            raise FileExistsError(f"Unexpected file in the export: {target}")
        if not target.exists():
            target.symlink_to(source.resolve())
    config = json.loads((run.snapshot / "config.json").read_text())
    trainable = getattr(run, "trainable", "qkv")
    config.update(
        architectures=["SlotQwen3ForCausalLM"],
        slot_mode=run.mode,
        sps_horizons=sps_horizons,
        slot_trainable=trainable,
    )
    write_json(folder / "config.json", config)
    if embeddings is None:
        embeddings = model.prediction.detach().cpu()[None]
    tensors = {"sps_prediction_embeddings": embeddings.detach().cpu().bfloat16()}
    for index, layer in enumerate(model.backbone.model.layers):
        names = ["q_proj"] if run.mode == "q_sps" else ["q_proj", "k_proj", "v_proj"]
        weights = [
            getattr(layer.self_attn, name).slot.weight.detach().cpu() for name in names
        ]
        tensors[f"slot_weights.{index}.weight"] = torch.cat(weights).bfloat16()
        if trainable == "qkvon":
            attention = layer.self_attn
            tensors[f"slot_o_proj.{index}.weight"] = (
                attention.o_proj.slot.weight.detach().cpu().bfloat16()
            )
            for position, name in enumerate(("q_norm", "k_norm")):
                tensors[f"slot_norms.{index}.{position}.weight"] = (
                    getattr(attention, name).slot.weight.detach().cpu().bfloat16()
                )
    save_file(tensors, str(folder / "slot.safetensors"))
    index = folder / "model.safetensors.index.json"
    if index.exists():
        # A sharded snapshot publishes its own weight map; the symlink becomes a file.
        mapping = dict(json.loads(index.read_text())["weight_map"])
    else:
        with safe_open(folder / "model.safetensors", framework="pt") as f:
            mapping = dict.fromkeys(f.keys(), "model.safetensors")
    mapping.update(dict.fromkeys(tensors, "slot.safetensors"))
    write_json(index, {"weight_map": mapping, "metadata": {}})


@torch.no_grad()
def audit_reference(model, device):
    prompt = [101, 2002, 383, 480, 832]
    ids = torch.tensor([prompt], device=device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        output = model(ids).logits.float().log_softmax(-1)[0]
        prompt_lp = output[:-1].gather(1, ids[0, 1:, None]).flatten().tolist()
        first = output[-1].argmax().item()
        second = (
            model(torch.tensor([prompt + [first]], device=device))
            .logits[0, -1]
            .float()
            .log_softmax(-1)
        )
    # Store distributions for two rows so nearly tied BF16 argmaxes are equivalent.
    return dict(
        prompt=prompt,
        prompt_lp=prompt_lp,
        first=first,
        first_logprobs=output[-1].cpu(),
        second_logprobs=second.cpu(),
    )


def train(run, work):
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("nccl")
    if dist.get_world_size() != run.gpus or run.batch % run.gpus:
        raise ValueError("Unexpected batch topology")
    torch.manual_seed(run.seed)
    # Only rank zero reads entire files for verification. Others mmap the same NFS bytes.
    if rank == 0:
        if digest(parent.PARENT) != parent.PARENT_SHA:
            raise ValueError("Parent checksum mismatch")
        rows = dataset(run, "train")
    dist.barrier()
    if rank:
        rows = np.memmap(run.data / "train.bin", mode="r", dtype=np.uint32).reshape(
            -1, run.context + 1
        )
    if run.start_row + run.steps * run.batch > len(rows):
        raise ValueError("Training range exceeds corpus")
    model = load_parent(run).to(device).eval()
    ids = torch.tensor([[101, 2002, 383, 480, 832]], device=device)
    with torch.no_grad():
        original = model.backbone(ids, use_cache=False).logits
        parent_logits = model(ids).logits
    attach_slot_projections(model, run.mode)
    with torch.no_grad():
        initial = model(ids, return_real_logits=True)
        torch.testing.assert_close(initial.logits, parent_logits, rtol=2e-4, atol=2e-4)
        torch.testing.assert_close(initial.real_logits, original, rtol=2e-4, atol=2e-4)
    del initial, parent_logits
    ddp = DistributedDataParallel(model, device_ids=[rank], broadcast_buffers=False)
    parameters = {n: p for n, p in model.named_parameters() if p.requires_grad}
    optim = torch.optim.AdamW(
        parameters.values(), lr=run.lr, betas=run.betas, weight_decay=run.decay
    )
    progress = work / "progress.pt"
    start = 0
    if run.phase == "train" and progress.is_file():
        state = torch.load(progress, map_location="cpu", weights_only=True)
        if state["run"] != asdict(run) or set(state["params"]) != set(parameters):
            raise RuntimeError("Incompatible resume state")
        model.load_state_dict(state["params"], strict=False)
        optim.load_state_dict(state["optimizer"])
        start = state["step"]
        del state
    accumulation = run.batch // run.gpus
    for step in range(start, run.steps):
        optim.zero_grad(set_to_none=True)
        for micro in range(accumulation):
            index = run.start_row + step * run.batch + micro * run.gpus + rank
            row = torch.tensor(rows[index].astype("int64"), device=device)[None]
            with ddp.no_sync() if micro + 1 < accumulation else nullcontext():
                loss, ce, kl = objective(ddp, row, run)
                (loss / accumulation).backward()
        norm = torch.nn.utils.clip_grad_norm_(
            parameters.values(), run.clip, error_if_nonfinite=True
        )
        optim.step()
        if rank == 0 and (step == 0 or (step + 1) % 16 == 0):
            print(
                dict(
                    step=step + 1,
                    micro_ce=ce.item(),
                    micro_kl=kl.item(),
                    norm=norm.item(),
                ),
                flush=True,
            )
        if run.phase == "train" and (step + 1) % run.interval == 0:
            if rank == 0:
                partial = progress.with_suffix(".tmp")
                torch.save(
                    dict(
                        run=asdict(run),
                        step=step + 1,
                        params={n: p.detach() for n, p in parameters.items()},
                        optimizer=optim.state_dict(),
                    ),
                    partial,
                )
                metrics = measure(model, dataset(run, "val"), run, device)
                write_json(work / f"val-{step + 1}.json", metrics)
                partial.replace(progress)
            dist.barrier()
    if rank == 0:
        with torch.no_grad():
            final = model(ids, return_real_logits=True)
            torch.testing.assert_close(
                final.real_logits, original, rtol=2e-4, atol=2e-4
            )
        export(model, run, work / "model")
        torch.save(audit_reference(model, device), work / "reference.pt")
        if run.phase == "train":
            write_json(
                work / "heldout.json", measure(model, dataset(run, "test"), run, device)
            )
        write_json(
            work / "trained.json",
            dict(
                run=asdict(run),
                parent=parent.PARENT_SHA,
                rows=[run.start_row, run.start_row + run.steps * run.batch],
                trainable=sum(p.numel() for p in parameters.values()),
            ),
        )
    dist.barrier()
    if rank == 0:
        progress.unlink(missing_ok=True)
    dist.destroy_process_group()
