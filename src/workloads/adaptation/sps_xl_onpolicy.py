"""Export, generate and pack on-policy FineWeb-Edu traces for the XL backbones."""

from bisect import bisect_left
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

from experiments.sps_xl_onpolicy import (
    DATA_BYTES,
    EOS_TOKEN_ID,
    GENERATE_TOKENS,
    PROMPT_TOKENS,
)
from workloads.evaluation.paper_benchmarks import digest, write_json

GENERATE_BATCH = 512


def _sha256_bytes(value):
    return hashlib.sha256(bytes(value)).hexdigest()


def _json_tensor_summary(tensors):
    return {
        "count": len(tensors),
        "parameters": int(sum(tensor.numel() for tensor in tensors.values())),
    }


def export_backbone(run, work):
    """Write the pretrained checkpoint as a bf16 Hugging Face-style vLLM model."""
    import torch
    from safetensors.torch import save_file

    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    path = run.checkpoint
    if not path.is_file():
        raise FileNotFoundError(f"Missing checkpoint {path}")
    state = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    model = state["model"]
    spec = state["config"]["model"]
    config = spec["config"]
    target = spec["_target_"]
    expected = {
        "ar": "modeling.models.full_attention_model.Model",
        "sps": "modeling.models.sps.SPSModel",
    }
    if target != expected[run.arm]:
        raise RuntimeError(f"Unexpected checkpoint target {target} for {run.arm}")
    if bool(config.get("bias", True)) is not False:
        raise ValueError("The exported model assumes attention and MLP projections without bias")
    if float(config.get("dropout", 0.0)) != 0.0:
        raise ValueError("The exported model assumes zero dropout")
    if int(config["hidden_size"]) % int(config["n_head"]):
        raise ValueError("hidden_size must be divisible by n_head")
    if run.arm == "sps":
        if int(config.get("window_size", -1)) != 0:
            raise ValueError("The SPS vLLM wrapper serves zero-window checkpoints only")
        predict_token = int(config.get("predict_token_id", -1))
        if not 0 <= predict_token < int(config["vocab_size"]):
            raise ValueError("Invalid SPS predict_token_id")

    def strip(name):
        key = f"_orig_mod.{name}"
        return model[key] if key in model else model[name]

    hidden = int(config["hidden_size"])
    layers = int(config["n_layer"])
    tensors = {}

    def put(name, value):
        tensor = value.to(torch.bfloat16).contiguous()
        if tensor.data_ptr() in {item.data_ptr() for item in tensors.values()}:
            raise RuntimeError(f"Shared storage in exported tensor {name}")
        tensors[name] = tensor

    put("model.embed_tokens.weight", strip("transformer.wte.weight"))
    put("lm_head.weight", strip("lm_head.weight"))
    put("model.norm.weight", strip("transformer.output_norm.weight"))
    for index in range(layers):
        prefix = f"transformer.h.{index}"
        out = f"model.layers.{index}"
        put(f"{out}.input_layernorm.weight", strip(f"{prefix}.attention_norm.weight"))
        put(
            f"{out}.post_attention_layernorm.weight",
            strip(f"{prefix}.mlp_norm.weight"),
        )
        qkv = strip(f"{prefix}.attn.c_attn.weight")
        q, k, v = qkv.split(hidden, dim=0)
        put(f"{out}.self_attn.q_proj.weight", q)
        put(f"{out}.self_attn.k_proj.weight", k)
        put(f"{out}.self_attn.v_proj.weight", v)
        put(f"{out}.self_attn.o_proj.weight", strip(f"{prefix}.attn.c_proj.weight"))
        put(f"{out}.mlp.gate_proj.weight", strip(f"{prefix}.mlp.gate_proj.weight"))
        put(f"{out}.mlp.up_proj.weight", strip(f"{prefix}.mlp.up_proj.weight"))
        put(f"{out}.mlp.down_proj.weight", strip(f"{prefix}.mlp.down_proj.weight"))

    weight_path = work / "model.safetensors"
    save_file(tensors, weight_path)
    summary = _json_tensor_summary(tensors)
    architecture = "StandardXLForCausalLM" if run.arm == "ar" else "SPSXLForCausalLM"
    vllm_config = {
        "architectures": [architecture],
        "model_type": "llama",
        "vocab_size": int(config["vocab_size"]),
        "hidden_size": hidden,
        "intermediate_size": int(config["intermediate_size"]),
        "num_hidden_layers": layers,
        "num_attention_heads": int(config["n_head"]),
        "num_key_value_heads": int(config["n_head"]),
        "head_dim": hidden // int(config["n_head"]),
        "max_position_embeddings": int(config["block_size"]),
        "rms_norm_eps": float(config["norm_eps"]),
        "hidden_act": "silu",
        "rope_theta": 10000.0,
        "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
        "tie_word_embeddings": False,
        "eos_token_id": int(config["eos_token_id"]),
        "bos_token_id": int(config["eos_token_id"]),
        "pad_token_id": int(config["pad_token_id"]),
        "attention_bias": False,
        "mlp_bias": False,
        "torch_dtype": "bfloat16",
    }
    if run.arm == "sps":
        vllm_config.update(
            sps_predict_token_id=int(config["predict_token_id"]),
            sps_window_size=int(config["window_size"]),
        )
    write_json(work / "config.json", vllm_config)
    write_json(
        work / "export.json",
        dict(
            arm=run.arm,
            source=str(path),
            source_bytes=path.stat().st_size,
            target=target,
            architecture=architecture,
            dtype="bfloat16",
            tensors=summary,
            weights_sha256=digest(weight_path),
            weights_bytes=weight_path.stat().st_size,
            config=vllm_config,
        ),
    )
    print(json.dumps(dict(arm=run.arm, exported=str(weight_path), **summary)), flush=True)


def _sample_starts(stream, count, rng, width, floor):
    """Non-overlapping EOS-free prompt windows drawn uniformly from the stream."""
    starts = []
    attempts = 0
    max_start = max(0, len(stream) - width)
    while len(starts) < count:
        attempts += 1
        if attempts > count * 100:
            raise RuntimeError("Cannot sample enough prompt windows")
        start = int(rng.integers(floor, max_start + 1))
        position = bisect_left(starts, start)
        if position and start - starts[position - 1] < width:
            continue
        if position < len(starts) and starts[position] - start < width:
            continue
        chunk = np.asarray(stream[start : start + width])
        if int((chunk == EOS_TOKEN_ID).sum()):
            continue
        starts.insert(position, start)
    return starts


def select_prompts(run, work):
    """Sample non-overlapping document windows and write prompt shards' source."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    streams = {}
    for split, expected in zip(("train", "val"), run.data_bytes, strict=True):
        path = Path(run.data) / f"{split}.bin"
        if path.stat().st_size != expected:
            raise ValueError(f"Unexpected {split} corpus size")
        if path.stat().st_size != DATA_BYTES[split]:
            raise ValueError(f"Corpus size changed for {split}")
        streams[split] = np.memmap(path, mode="r", dtype=np.uint16)
    window = run.window_tokens
    rng = np.random.default_rng(run.seed)
    train_starts = _sample_starts(
        streams["train"], run.train_prompts, rng, run.prompt_tokens, floor=0
    )
    val_floor = run.skip_val_rows * window
    heldout_starts = _sample_starts(
        streams["val"],
        run.val_prompts + run.test_prompts,
        np.random.default_rng(run.seed + 1),
        run.prompt_tokens,
        floor=val_floor,
    )
    starts = train_starts + heldout_starts
    prompts = np.stack(
        [np.asarray(streams["train" if i < run.train_prompts else "val"][start : start + run.prompt_tokens], dtype=np.uint16)
         for i, start in enumerate(starts)]
    )
    splits = np.zeros(len(starts), dtype=np.uint8)
    val_begin = run.train_prompts
    test_begin = val_begin + run.val_prompts
    splits[val_begin:test_begin] = 1
    splits[test_begin:] = 2
    np.save(work / "prompts.npy", prompts)
    np.save(work / "splits.npy", splits)
    shards = run.shards
    heldout_total = run.val_prompts + run.test_prompts
    plan = [
        dict(
            train=[
                index * run.train_prompts // shards,
                (index + 1) * run.train_prompts // shards,
            ],
            heldout=[
                run.train_prompts + index * heldout_total // shards,
                run.train_prompts + (index + 1) * heldout_total // shards,
            ],
        )
        for index in range(shards)
    ]
    manifest = dict(
        dataset="HuggingFaceFW/fineweb-edu",
        data_root=str(run.data),
        data_bytes={"train": DATA_BYTES["train"], "val": DATA_BYTES["val"]},
        prompt_tokens=run.prompt_tokens,
        generate_tokens=run.generate_tokens,
        window_tokens=window,
        seed=run.seed,
        skip_val_rows=run.skip_val_rows,
        prompt_rule="uniform EOS-free prompt windows; continuation may stop naturally at EOS",
        counts={
            "train": run.train_prompts,
            "val": run.val_prompts,
            "test": run.test_prompts,
        },
        starts={"train": train_starts, "val": heldout_starts[: run.val_prompts], "test": heldout_starts[run.val_prompts :]},
        shards=plan,
        sha256={
            "prompts": digest(work / "prompts.npy"),
            "splits": digest(work / "splits.npy"),
        },
        bytes={
            "prompts": (work / "prompts.npy").stat().st_size,
            "splits": (work / "splits.npy").stat().st_size,
        },
    )
    write_json(work / "manifest.json", manifest)
    print(json.dumps(dict(prompts=int(len(prompts)), shards=shards)), flush=True)
    return manifest


def shard_indices(manifest, index):
    plan = manifest["shards"][index]
    train_begin, train_end = plan["train"]
    held_begin, held_end = plan["heldout"]
    return np.concatenate(
        (
            np.arange(train_begin, train_end, dtype=np.int64),
            np.arange(held_begin, held_end, dtype=np.int64),
        )
    )


def _load_records(path):
    if not path.exists():
        return []
    records = []
    for raw in path.read_text().splitlines():
        raw = raw.strip()
        if not raw:
            continue
        try:
            records.append(json.loads(raw))
        except json.JSONDecodeError:
            break
    return records


def _percentiles(values):
    if not values:
        return dict(count=0)
    array = np.asarray(values, dtype=np.float64)
    return dict(
        count=len(array),
        min=float(array.min()),
        p25=float(np.percentile(array, 25)),
        median=float(np.percentile(array, 50)),
        p75=float(np.percentile(array, 75)),
        max=float(array.max()),
    )


def register_vllm_models():
    """Make the custom XL classes importable by vLLM's registry inspection."""
    src = str(Path(__file__).resolve().parents[2])
    if src not in os.environ.get("PYTHONPATH", "").split(os.pathsep):
        os.environ["PYTHONPATH"] = src + os.pathsep + os.environ.get("PYTHONPATH", "")
    import sys

    if src not in sys.path:
        sys.path.insert(0, src)
    from vllm import ModelRegistry

    for name in ("StandardXLForCausalLM", "SPSXLForCausalLM"):
        ModelRegistry.register_model(name, f"workloads.serving.sps_xl:{name}")


def _allowed_tokens(arm):
    """Only the GPT-2 text vocabulary and EOS; every padded or SPS special id is invalid."""
    del arm
    return list(range(EOS_TOKEN_ID + 1))


def generate(run, work):
    """Generate greedy on-policy continuations for one arm's row shard."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    prompt_dir = run.prompts.parent
    manifest = json.loads((prompt_dir / "manifest.json").read_text())
    prompts = np.load(run.prompts)
    splits = np.load(run.splits)
    if prompts.shape[1] != run.prompt_tokens:
        raise ValueError("Prompt width mismatch")
    if digest(run.prompts) != manifest["sha256"]["prompts"]:
        raise ValueError("Prompt digest mismatch")
    if digest(run.splits) != manifest["sha256"]["splits"]:
        raise ValueError("Splits digest mismatch")
    indices = shard_indices(manifest, run.index)
    out_file = work / "records.jsonl"
    existing = _load_records(out_file)
    done = {int(record["index"]) for record in existing}
    todo = [int(index) for index in indices if int(index) not in done]
    def done_record(records, seconds):
        lengths = [len(record["generated_ids"]) for record in records]
        return dict(
            arm=run.arm,
            shard=run.index,
            records=len(records),
            generated_tokens=int(sum(lengths)),
            finish_reasons=dict(Counter(record["finish_reason"] for record in records)),
            lengths=_percentiles(lengths),
            seconds=seconds,
            concurrency=run.concurrency,
            context=run.context,
            prompt_manifest_sha256=manifest["sha256"]["prompts"],
            runtime_commit=run.runtime_commit,
        )

    if not todo:
        out_file.touch()
        previous = work / "done.json"
        seconds = (
            json.loads(previous.read_text()).get("seconds", 0.0)
            if previous.is_file()
            else 0.0
        )
        write_json(work / "done.json", done_record(existing, seconds))
        return

    out_file.write_text("".join(json.dumps(record) + "\n" for record in existing))
    register_vllm_models()
    from vllm import LLM, SamplingParams

    params = SamplingParams(
        temperature=0,
        max_tokens=run.generate_tokens,
        stop_token_ids=[EOS_TOKEN_ID],
        allowed_token_ids=_allowed_tokens(run.arm),
        detokenize=False,
    )
    began = time.monotonic()
    engine = LLM(
        model=str(run.export),
        dtype="bfloat16",
        max_model_len=run.context,
        max_num_seqs=run.concurrency,
        gpu_memory_utilization=run.gpu_memory_utilization,
        enforce_eager=run.enforce_eager,
        attention_config={"backend": "TRITON_ATTN"},
        skip_tokenizer_init=True,
        disable_log_stats=True,
    )
    for start in range(0, len(todo), GENERATE_BATCH):
        batch = todo[start : start + GENERATE_BATCH]
        inputs = [{"prompt_token_ids": prompts[index].tolist()} for index in batch]
        outputs = engine.generate(inputs, params, use_tqdm=False)
        lines = []
        for index, response in zip(batch, outputs, strict=True):
            out, = response.outputs
            token_ids = list(out.token_ids)
            if out.finish_reason == "stop" and (
                not token_ids or token_ids[-1] != EOS_TOKEN_ID
            ):
                token_ids.append(EOS_TOKEN_ID)
            record = dict(
                index=int(index),
                split=int(splits[index]),
                prompt_sha256=_sha256_bytes(prompts[index].tobytes()),
                generated_ids=token_ids,
                finish_reason=out.finish_reason,
            )
            lines.append(json.dumps(record) + "\n")
        with out_file.open("a") as stream:
            stream.writelines(lines)
        print(
            json.dumps(
                dict(
                    arm=run.arm,
                    shard=run.index,
                    done=min(start + len(batch), len(todo)),
                    total=len(todo),
                    seconds=round(time.monotonic() - began, 1),
                )
            ),
            flush=True,
        )
    records = _load_records(out_file)
    write_json(work / "done.json", done_record(records, time.monotonic() - began))


def pack(run, work):
    """Pack one arm's shard traces into fixed 2048-token rows with on-policy masks."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    prompt_dir = run.prompts.parent
    manifest = json.loads((prompt_dir / "manifest.json").read_text())
    prompts = np.load(run.prompts)
    splits = np.load(run.splits)
    records = {}
    for shard in run.shard_outputs:
        path = shard / "records.jsonl"
        if not path.is_file():
            raise FileNotFoundError(f"Missing shard records {path}")
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            index = int(record["index"])
            if index in records:
                raise ValueError(f"Duplicate prompt index {index}")
            if record["prompt_sha256"] != _sha256_bytes(prompts[index].tobytes()):
                raise ValueError(f"Prompt hash mismatch at {index}")
            if int(record["split"]) != int(splits[index]):
                raise ValueError(f"Split mismatch at {index}")
            records[index] = record
    expected = {
        "train": range(0, manifest["counts"]["train"]),
        "val": range(manifest["counts"]["train"], manifest["counts"]["train"] + manifest["counts"]["val"]),
        "test": range(manifest["counts"]["train"] + manifest["counts"]["val"], len(prompts)),
    }
    if set(records) != set(range(len(prompts))):
        missing = sorted(set(range(len(prompts))) - set(records))
        raise ValueError(f"Missing records: {missing[:10]}")
    context = run.context
    prompt_len = int(prompts.shape[1])
    if prompt_len >= context:
        raise ValueError("Prompt does not leave room for a continuation token")
    generated = []
    finish = Counter()
    sizes = {}
    for split in ("train", "val", "test"):
        indices = list(expected[split])
        rows = np.empty((len(indices), context), dtype=np.uint16)
        masks = np.zeros((len(indices), context), dtype=np.uint8)
        for row_index, index in enumerate(indices):
            record = records[index]
            token_ids = record["generated_ids"]
            if len(token_ids) > context - prompt_len:
                raise ValueError(f"Continuation too long at {index}")
            row = np.full(context, EOS_TOKEN_ID, dtype=np.uint16)
            row[:prompt_len] = prompts[index]
            row[prompt_len : prompt_len + len(token_ids)] = np.asarray(token_ids, dtype=np.uint16)
            mask = np.zeros(context, dtype=np.uint8)
            mask[prompt_len : prompt_len + len(token_ids)] = 1
            rows[row_index] = row
            masks[row_index] = mask
            generated.append(len(token_ids))
            finish[record["finish_reason"]] += 1
        token_path = work / f"{split}.bin"
        mask_path = work / f"{split}.mask.bin"
        rows.tofile(token_path)
        masks.tofile(mask_path)
        sizes[f"{split}.bin"] = token_path.stat().st_size
        sizes[f"{split}.mask.bin"] = mask_path.stat().st_size
    files = [f"{split}.bin" for split in ("train", "val", "test")] + [
        f"{split}.mask.bin" for split in ("train", "val", "test")
    ]
    result = dict(
        arm=run.arm,
        context=context,
        prompt_tokens=prompt_len,
        generated_tokens=int(sum(generated)),
        generated_lengths=_percentiles(generated),
        finish_reasons=dict(finish),
        rows={split: len(list(expected[split])) for split in ("train", "val", "test")},
        prompt_manifest_sha256=manifest["sha256"]["prompts"],
        trace_shards={
            str(index): digest(path / "records.jsonl")
            for index, path in enumerate(run.shard_outputs)
        },
        sizes=sizes,
        sha256={name: digest(work / name) for name in files},
    )
    write_json(work / "manifest.json", result)
    print(json.dumps(dict(arm=run.arm, rows=result["rows"], generated=result["generated_tokens"])), flush=True)
    return result
