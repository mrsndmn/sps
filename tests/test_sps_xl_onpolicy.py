"""Configuration, launch wiring and data-stage checks for the XL on-policy family."""

from dataclasses import replace
import importlib.util
import json
import os
from pathlib import Path
import runpy
import shlex
import subprocess
import sys

import numpy as np
import pytest
import torch

from experiments.sps_xl_onpolicy import (
    ARMS,
    CONCURRENCY,
    DraftTrain,
    ExportBackbone,
    SpsXlOnpolicy,
    TracePack,
    TracePrompts,
    TraceShard,
)
from orchestration.named.registry import family_runs
from workloads.adaptation import sps_xl_onpolicy as worker
from workloads.evaluation.paper_benchmarks import digest, write_json

REPO = Path(__file__).resolve().parents[1]
SUITE = "ar-sps-qwen3-1.7b-instruct"


def preview(*args, env=None):
    out = subprocess.check_output(
        [sys.executable, *args], text=True, env=env, cwd=REPO, stderr=subprocess.DEVNULL
    )
    return json.loads(out[out.index("{") :])


def _cli_module():
    path = REPO / "scripts/adaptation/sps_xl_onpolicy.py"
    spec = importlib.util.spec_from_file_location("sps_xl_onpolicy_cli", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_family_lists_export_prompts_four_shards_per_arm_and_pack():
    configs = SpsXlOnpolicy.experiment_configs()
    assert [type(run) for run in configs] == [
        ExportBackbone,
        ExportBackbone,
        TracePrompts,
        *([TraceShard] * 8),
        TracePack,
        TracePack,
        DraftTrain,
        DraftTrain,
        TracePrompts,
        *([TraceShard] * 24),
        TracePack,
        TracePack,
        DraftTrain,
        DraftTrain,
        DraftTrain,
        DraftTrain,
        DraftTrain,
        DraftTrain,
    ]
    assert {run.name for run in configs} == {
        "export-ar",
        "export-sps",
        "prompts",
        *[f"{arm}-shard-{index}" for arm in ARMS for index in range(4)],
        "pack-ar",
        "pack-sps",
        "ar-qkvon",
        "sps-qkvon",
        "prompts-10x",
        *[f"{arm}-10x-shard-{index}" for arm in ARMS for index in range(12)],
        "pack-ar-10x",
        "pack-sps-10x",
        "ar-qkvon-10x",
        "sps-qkvon-10x",
        "ar-qkvon-10x-h32",
        "sps-qkvon-10x-h32",
        "ar-qkvon-10x-h16",
        "sps-qkvon-10x-h16",
    }
    runs = family_runs("sps-xl-onpolicy")
    assert set(runs) == {(run.name, run.phase) for run in configs}
    assert all((REPO / run.script).is_file() for run in runs.values())
    table = {(run.name, run.phase): run for run in configs}
    assert all(
        (run.gpus, run.nodes)
        == (
            (8, 2)
            if isinstance(run, DraftTrain) and run.tag == "10x" and run.variant != "h32"
            else (4, 1)
            if isinstance(run, DraftTrain)
            else (1, 1)
        )
        for run in configs
    )
    train = table["ar-qkvon", "train"]
    assert (train.steps, train.interval, train.epochs, train.batch, train.group) == (300, 50, 3, 64, 4)
    assert (train.horizons, train.anchors, train.context, train.trainable) == (8, 128, 2048, "qkvon")
    assert train.steps * train.batch <= train.epochs * 8192
    assert [name for name, _ in train.evaluation_sets] == ["onpolicy", "corpus"]
    assert train.data_dir.name == "ar"
    assert all(
        (run.concurrency, run.context, run.enforce_eager) == (512, 2048, True)
        for run in configs
        if isinstance(run, TraceShard)
    )
    assert table["export-ar", "prepare"].checkpoint.name.startswith("ckpt_tokens_30826954752")
    assert table["export-sps", "prepare"].checkpoint.name.startswith("ckpt_tokens_20000145408")
    assert table["prompts", "prepare"].output.name == "prompts"
    assert table["pack-ar", "pack"].output.name == "ar"
    large_prompts = next(
        run for run in configs if isinstance(run, TracePrompts) and run.tag == "10x"
    )
    assert (
        large_prompts.train_prompts,
        large_prompts.val_prompts,
        large_prompts.test_prompts,
        large_prompts.shards,
    ) == (81920, 32, 32, 12)
    assert large_prompts.output.parent.name == "traces-10x"
    large_shard = table["ar-10x-shard-0", "trace"]
    assert large_shard.shards == 12 and large_shard.name == "ar-10x-shard-0"
    assert large_shard.prompts.parent.parent.name == "traces-10x"
    assert large_shard.output.parent.parent.name == "traces-10x"
    large_pack = table["pack-sps-10x", "pack"]
    assert large_pack.shards == 12 and len(large_pack.shard_outputs) == 12
    assert large_pack.output.parent.name == "data-onpolicy-10x"
    assert large_pack.prompts.parent.parent.name == "traces-10x"
    large_train = table["sps-qkvon-10x", "train"]
    assert (large_train.steps, large_train.interval, large_train.nodes, large_train.gpus) == (
        3000, 250, 2, 8
    )
    assert large_train.steps * large_train.batch <= large_train.epochs * 81920
    assert large_train.data_dir.parent.name == "data-onpolicy-10x"
    assert large_train.output.name == "train"
    assert large_train.output.parent.name == "sps-qkvon-10x"
    h32 = table["ar-qkvon-10x-h32", "train"]
    assert (h32.horizons, h32.anchors, h32.batch, h32.group) == (32, 32, 64, 4)
    assert (h32.steps, h32.interval, h32.nodes, h32.gpus, h32.epochs) == (
        3000, 250, 1, 4, 3
    )
    assert h32.steps * h32.batch <= h32.epochs * 81920
    assert h32.data_dir.parent.name == "data-onpolicy-10x"
    assert h32.output.parent.name == "ar-qkvon-10x-h32"
    h16 = table["sps-qkvon-10x-h16", "train"]
    assert (h16.horizons, h16.anchors, h16.batch, h16.group) == (16, 64, 64, 4)
    assert (h16.steps, h16.interval, h16.nodes, h16.gpus) == (3000, 250, 2, 8)
    assert h16.data_dir.parent.name == "data-onpolicy-10x"
    assert h16.output.parent.name == "sps-qkvon-10x-h16"


def test_requirements_gate_shards_and_packs():
    cli = _cli_module()
    runs = {(run.name, run.phase): run for run in SpsXlOnpolicy.experiment_configs()}
    assert cli.requirements(runs["export-ar", "prepare"], runs) == []
    assert cli.requirements(runs["prompts", "prepare"], runs) == []
    shard = runs["ar-shard-0", "trace"]
    assert cli.requirements(shard, runs) == [
        (shard.prompts.parent, "manifest.json"),
        (shard.export, "export.json"),
        (shard.export, "model.safetensors"),
    ]
    pack = runs["pack-ar", "pack"]
    assert cli.requirements(pack, runs) == [
        (pack.prompts.parent, "manifest.json"),
        *( (path, "done.json") for path in pack.shard_outputs ),
    ]
    train = runs["ar-qkvon", "train"]
    assert cli.requirements(train, runs) == [
        (train.data_dir, "manifest.json"),
        (train.checkpoint.parent, train.checkpoint.name),
    ]
    large_shard = runs["ar-10x-shard-0", "trace"]
    assert cli.requirements(large_shard, runs) == [
        (large_shard.prompts.parent, "manifest.json"),
        (large_shard.export, "export.json"),
        (large_shard.export, "model.safetensors"),
    ]
    large_pack = runs["pack-ar-10x", "pack"]
    assert cli.requirements(large_pack, runs) == [
        (large_pack.prompts.parent, "manifest.json"),
        *((path, "done.json") for path in large_pack.shard_outputs),
    ]


def test_native_preview_matches_named_launcher_and_uses_runtime():
    for name, phase in (("prompts", "prepare"), ("ar-shard-0", "trace"), ("pack-sps", "pack"), ("export-ar", "prepare")):
        native = preview(
            "scripts/adaptation/sps_xl_onpolicy.py",
            name,
            phase,
            "--dry",
            env=dict(os.environ, SPS_EXPERIMENT_SUITE=SUITE),
        )
        named = preview(
            "scripts/run_train_jobs.py",
            "--experiment",
            f"sps-xl-onpolicy/{name}",
            "--phase",
            phase,
            "--dry",
        )
        assert native == named
        assert native["payload"]["instance_type"] == "a100.1gpu"
        command = shlex.split(shlex.split(native["payload"]["script"])[-1])
        if phase == "trace":
            assert command[0].endswith("/vllm-runtime/python")
        else:
            assert command[0].endswith("/.venv/bin/python")
        worker_args = command[command.index("scripts/adaptation/sps_xl_onpolicy.py") + 1 :]
        action = {"prepare": "select" if name == "prompts" else "export", "trace": "generate", "pack": "pack"}[phase]
        assert worker_args == [name, phase, "--worker", action]


def test_train_preview_uses_four_gpus_and_torchrun():
    native = preview(
        "scripts/adaptation/sps_xl_onpolicy.py",
        "sps-qkvon",
        "train",
        "--dry",
        env=dict(os.environ, SPS_EXPERIMENT_SUITE=SUITE),
    )
    named = preview(
        "scripts/run_train_jobs.py",
        "--experiment",
        "sps-xl-onpolicy/sps-qkvon",
        "--phase",
        "train",
        "--dry",
    )
    assert native == named
    payload = native["payload"]
    assert payload["instance_type"] == "a100.4gpu"
    assert "SPS_MPI_NODES" not in payload["env_variables"]
    command = shlex.split(shlex.split(payload["script"])[-1])
    assert command[1:5] == ["-m", "torch.distributed.run", "--standalone", "--nproc-per-node=4"]
    worker_args = command[command.index("scripts/adaptation/sps_xl_onpolicy.py") + 1 :]
    assert worker_args == ["sps-qkvon", "train", "--worker", "train"]


def test_large_train_preview_uses_two_nodes_of_four_gpus():
    native = preview(
        "scripts/adaptation/sps_xl_onpolicy.py",
        "ar-qkvon-10x",
        "train",
        "--dry",
        env=dict(os.environ, SPS_EXPERIMENT_SUITE=SUITE),
    )
    named = preview(
        "scripts/run_train_jobs.py",
        "--experiment",
        "sps-xl-onpolicy/ar-qkvon-10x",
        "--phase",
        "train",
        "--dry",
    )
    assert native == named
    payload = native["payload"]
    assert payload["instance_type"] == "a100.4gpu"
    assert (payload["n_workers"], payload["processes_per_worker"]) == (2, 4)
    assert payload["env_variables"]["SPS_MPI_NODES"] == "2"
    assert payload["env_variables"]["SPS_MPI_GPUS_PER_NODE"] == "4"
    assert "torch.distributed.run" not in payload["script"]
    command = shlex.split(shlex.split(payload["script"])[-1])
    assert command[-4:] == ["ar-qkvon-10x", "train", "--worker", "train"]


def test_horizon_train_preview_uses_one_four_gpu_instance():
    for name in ("ar-qkvon-10x-h32",):
        native = preview(
            "scripts/adaptation/sps_xl_onpolicy.py",
            name,
            "train",
            "--dry",
            env=dict(os.environ, SPS_EXPERIMENT_SUITE=SUITE),
        )
        named = preview(
            "scripts/run_train_jobs.py",
            "--experiment",
            f"sps-xl-onpolicy/{name}",
            "--phase",
            "train",
            "--dry",
        )
        assert native == named
        payload = native["payload"]
        assert payload["instance_type"] == "a100.4gpu"
        assert (payload["n_workers"], payload["processes_per_worker"]) == (1, 1)
        assert "SPS_MPI_NODES" not in payload["env_variables"]
        command = shlex.split(shlex.split(payload["script"])[-1])
        assert command[1:5] == ["-m", "torch.distributed.run", "--standalone", "--nproc-per-node=4"]
        worker_args = command[command.index("scripts/adaptation/sps_xl_onpolicy.py") + 1 :]
        assert worker_args == [name, "train", "--worker", "train"]


def test_h16_train_preview_uses_two_four_gpu_nodes():
    name = "sps-qkvon-10x-h16"
    native = preview(
        "scripts/adaptation/sps_xl_onpolicy.py",
        name,
        "train",
        "--dry",
        env=dict(os.environ, SPS_EXPERIMENT_SUITE=SUITE),
    )
    named = preview(
        "scripts/run_train_jobs.py",
        "--experiment",
        f"sps-xl-onpolicy/{name}",
        "--phase",
        "train",
        "--dry",
    )
    assert native == named
    payload = native["payload"]
    assert payload["instance_type"] == "a100.4gpu"
    assert (payload["n_workers"], payload["processes_per_worker"]) == (2, 4)
    assert payload["env_variables"]["SPS_MPI_NODES"] == "2"
    assert payload["env_variables"]["SPS_MPI_GPUS_PER_NODE"] == "4"
    assert "torch.distributed.run" not in payload["script"]
    command = shlex.split(shlex.split(payload["script"])[-1])
    assert command[-4:] == [name, "train", "--worker", "train"]


def test_export_maps_weights_and_config(tmp_path, monkeypatch):
    from modeling.models.full_attention_model import Model, ModelConfig

    torch.manual_seed(0)
    dim = dict(
        vocab_size=128, block_size=32, n_layer=2, n_head=4, hidden_size=64,
        intermediate_size=192, norm_eps=1e-6, dropout=0.0, bias=False,
        eos_token_id=3, pad_token_id=4,
    )
    model = Model(ModelConfig(use_triton_full_attention=False, **dim))
    weights = {f"_orig_mod.{name}": value.detach() for name, value in model.state_dict().items()}
    spec = {
        "_target_": "modeling.models.full_attention_model.Model",
        "config": {"_target_": "modeling.models.full_attention_model.ModelConfig", **dim},
    }
    source = tmp_path / "source.pt"
    torch.save(dict(model=weights, config={"model": spec}, optimizer={}), source)
    import experiments.sps_xl_onpolicy as family

    monkeypatch.setitem(family.CHECKPOINTS, "ar", source)
    run = ExportBackbone("ar")
    work = tmp_path / "export"
    worker.export_backbone(run, work)
    from safetensors.torch import load_file

    tensors = load_file(work / "model.safetensors")
    assert tensors["model.embed_tokens.weight"].dtype == torch.bfloat16
    assert tensors["model.layers.0.self_attn.q_proj.weight"].shape == (64, 64)
    assert tensors["model.layers.1.mlp.down_proj.weight"].shape == (64, 192)
    config = json.loads((work / "config.json").read_text())
    assert config["architectures"] == ["StandardXLForCausalLM"]
    assert config["model_type"] == "llama"
    assert config["num_attention_heads"] == 4
    assert config["head_dim"] == 16
    record = json.loads((work / "export.json").read_text())
    assert record["arm"] == "ar" and record["tensors"]["count"] == len(tensors)


def test_sps_export_writes_zero_window_config(tmp_path, monkeypatch):
    from modeling.models.sps import SPSConfig, SPSModel

    torch.manual_seed(0)
    dim = dict(
        vocab_size=128, block_size=32, n_layer=2, n_head=4, hidden_size=64,
        intermediate_size=192, norm_eps=1e-6, dropout=0.0, bias=False,
        eos_token_id=3, pad_token_id=4,
    )
    model = SPSModel(
        SPSConfig(predict_token_id=5, window_size=0, warp_specialize=False, **dim)
    )
    weights = {f"_orig_mod.{name}": value.detach() for name, value in model.state_dict().items()}
    spec = {
        "_target_": "modeling.models.sps.SPSModel",
        "config": {"_target_": "modeling.models.sps.SPSConfig", "predict_token_id": 5, "window_size": 0, **dim},
    }
    source = tmp_path / "source.pt"
    torch.save(dict(model=weights, config={"model": spec}, optimizer={}), source)
    import experiments.sps_xl_onpolicy as family

    monkeypatch.setitem(family.CHECKPOINTS, "sps", source)
    work = tmp_path / "export"
    worker.export_backbone(ExportBackbone("sps"), work)
    config = json.loads((work / "config.json").read_text())
    assert config["architectures"] == ["SPSXLForCausalLM"]
    assert config["sps_predict_token_id"] == 5 and config["sps_window_size"] == 0
    record = json.loads((work / "export.json").read_text())
    assert record["arm"] == "sps" and record["tensors"]["count"] == 21


def test_export_rejects_nonzero_window_sps(tmp_path, monkeypatch):
    from modeling.models.sps import SPSConfig, SPSModel

    dim = dict(
        vocab_size=128, block_size=32, n_layer=1, n_head=4, hidden_size=64,
        intermediate_size=192, norm_eps=1e-6, dropout=0.0, bias=False,
        eos_token_id=3, pad_token_id=4,
    )
    model = SPSModel(SPSConfig(predict_token_id=5, window_size=64, warp_specialize=False, **dim))
    weights = {f"_orig_mod.{name}": value.detach() for name, value in model.state_dict().items()}
    spec = {
        "_target_": "modeling.models.sps.SPSModel",
        "config": {"_target_": "modeling.models.sps.SPSConfig", "predict_token_id": 5, "window_size": 64, **dim},
    }
    source = tmp_path / "source.pt"
    torch.save(dict(model=weights, config={"model": spec}, optimizer={}), source)
    import experiments.sps_xl_onpolicy as family

    monkeypatch.setitem(family.CHECKPOINTS, "sps", source)
    with pytest.raises(ValueError, match="zero-window"):
        worker.export_backbone(ExportBackbone("sps"), tmp_path / "export")


def test_prompt_selection_and_shard_indices(tmp_path, monkeypatch):
    train = np.arange(1, 301, dtype=np.uint16)
    val = np.arange(1001, 1301, dtype=np.uint16)
    (tmp_path / "train.bin").write_bytes(train.tobytes())
    (tmp_path / "val.bin").write_bytes(val.tobytes())
    monkeypatch.setattr(worker, "DATA_BYTES", {"train": train.nbytes, "val": val.nbytes})
    monkeypatch.setattr(TracePrompts, "data", tmp_path)
    run = TracePrompts(
        data_bytes=(train.nbytes, val.nbytes),
        train_prompts=8,
        val_prompts=4,
        test_prompts=4,
        prompt_tokens=4,
        generate_tokens=4,
        window_tokens=8,
        shards=4,
        skip_val_rows=1,
        seed=7,
    )
    work = tmp_path / "work"
    manifest = worker.select_prompts(run, work)
    prompts = np.load(work / "prompts.npy")
    splits = np.load(work / "splits.npy")
    assert prompts.shape == (16, 4) and prompts.dtype == np.uint16
    assert splits.tolist() == [0] * 8 + [1] * 4 + [2] * 4
    assert manifest["counts"] == {"train": 8, "val": 4, "test": 4}
    assert not np.isin(prompts, 50256).any()
    assert manifest["sha256"]["prompts"] == digest(work / "prompts.npy")
    for index in range(4):
        indices = worker.shard_indices(manifest, index)
        assert len(indices) == 4
        assert splits[indices].tolist().count(0) == 2
    # Val/test held-out prompts avoid the first skipped rows of val.bin.
    assert (prompts[8:] >= 1001 + 8).all()


def test_allowed_tokens_cover_only_text_and_eos():
    for arm in ("ar", "sps"):
        allowed = worker._allowed_tokens(arm)
        assert allowed == list(range(50257))
        assert 50256 in allowed and 50257 not in allowed and 50303 not in allowed


def test_pack_builds_rows_masks_and_manifest(tmp_path, monkeypatch):
    monkeypatch.setattr(TracePrompts, "root", tmp_path)
    monkeypatch.setattr(TracePack, "root", tmp_path)
    train = np.arange(1, 301, dtype=np.uint16)
    val = np.arange(1001, 1301, dtype=np.uint16)
    (tmp_path / "train.bin").write_bytes(train.tobytes())
    (tmp_path / "val.bin").write_bytes(val.tobytes())
    monkeypatch.setattr(worker, "DATA_BYTES", {"train": train.nbytes, "val": val.nbytes})
    monkeypatch.setattr(TracePrompts, "data", tmp_path)
    prompts_run = TracePrompts(
        data_bytes=(train.nbytes, val.nbytes),
        train_prompts=8,
        val_prompts=4,
        test_prompts=4,
        prompt_tokens=4,
        generate_tokens=4,
        window_tokens=8,
        shards=4,
        skip_val_rows=1,
        seed=7,
    )
    prompt_work = tmp_path / "traces" / "prompts"
    manifest = worker.select_prompts(prompts_run, prompt_work)
    prompts = np.load(prompt_work / "prompts.npy")
    splits = np.load(prompt_work / "splits.npy")
    records_by_shard = {index: [] for index in range(4)}
    for shard in range(4):
        for index in worker.shard_indices(manifest, shard):
            index = int(index)
            # One trace stops early with a terminal EOS, the others fill the budget.
            generated = [7, 8, 50256] if index == 0 else [9, 10, 11, 12]
            records_by_shard[shard].append(
                dict(
                    index=index,
                    split=int(splits[index]),
                    prompt_sha256=worker._sha256_bytes(prompts[index].tobytes()),
                    generated_ids=generated,
                    finish_reason="stop" if index == 0 else "length",
                )
            )
        directory = tmp_path / "traces" / "ar" / f"shard-{shard}"
        directory.mkdir(parents=True)
        (directory / "records.jsonl").write_text(
            "".join(json.dumps(record) + "\n" for record in records_by_shard[shard])
        )
    pack_run = TracePack("ar", context=8)
    result = worker.pack(pack_run, tmp_path / "data-onpolicy" / "ar")
    rows = np.fromfile(tmp_path / "data-onpolicy" / "ar" / "train.bin", dtype=np.uint16).reshape(-1, 8)
    masks = np.fromfile(tmp_path / "data-onpolicy" / "ar" / "train.mask.bin", dtype=np.uint8).reshape(-1, 8)
    assert result["rows"] == {"train": 8, "val": 4, "test": 4}
    assert rows.shape == (8, 8) and masks.shape == (8, 8)
    assert rows[0, :4].tolist() == prompts[0].tolist()
    assert rows[0, 4:7].tolist() == [7, 8, 50256]
    assert rows[0, 7].tolist() == 50256
    assert masks[0].tolist() == [0, 0, 0, 0, 1, 1, 1, 0]
    assert masks[1].tolist() == [0, 0, 0, 0, 1, 1, 1, 1]
    assert result["finish_reasons"] == {"stop": 1, "length": 15}
    assert result["sha256"]["train.bin"] == digest(tmp_path / "data-onpolicy" / "ar" / "train.bin")


def test_load_records_drops_a_torn_tail(tmp_path):
    path = tmp_path / "records.jsonl"
    good = {"index": 0, "generated_ids": [1, 2]}
    path.write_text(json.dumps(good) + "\n" + '{"index": 1, "gener')
    assert worker._load_records(path) == [good]


def test_masked_microbatch_samples_only_on_policy_targets():
    from workloads.adaptation import sps_xl_onpolicy_train as trainer

    row = np.arange(10, dtype=np.uint16)[None]
    mask = np.array([[0, 0, 0, 0, 1, 1, 1, 1, 1, 0]], dtype=np.uint8)
    run = DraftTrain("ar", horizons=3, anchors=4, context=10, seed=7)
    tokens, anchors, starts, positions, teacher, valid, labels = trainer.microbatch(
        row, mask, 0, run, torch.device("cpu"), 50256
    )
    assert sorted(anchors[0].tolist()) == [3, 4, 5, 6]
    assert starts[0].tolist() == [0, 0, 0, 0]
    for anchor, ok, teacher_pos, gold in zip(
        anchors[0].tolist(), valid[0].tolist(), teacher[0].tolist(), labels[0].tolist(), strict=True
    ):
        for horizon, (is_valid, tpos, token) in enumerate(zip(ok, teacher_pos, gold, strict=True), 1):
            expected_valid = anchor + horizon <= 8
            assert is_valid == expected_valid
            assert tpos == anchor + horizon - 1
            assert token == anchor + horizon


def test_eval_rows_uses_off_policy_slices_and_on_policy_masks(tmp_path):
    from workloads.adaptation import sps_xl_onpolicy_train as trainer

    run = DraftTrain("ar", val_rows=2, context=4)
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    corpus_rows = np.arange(4 * 4, dtype=np.uint16).reshape(4, 4)
    corpus_rows.tofile(corpus / "val.bin")
    val_rows, val_mask = trainer.eval_rows(corpus, "val", run)
    test_rows, test_mask = trainer.eval_rows(corpus, "test", run)
    assert val_mask is None and test_mask is None
    assert val_rows.tolist() == corpus_rows[:2].tolist()
    assert test_rows.tolist() == corpus_rows[2:4].tolist()

    onpolicy = tmp_path / "onpolicy"
    onpolicy.mkdir()
    val_tokens = np.arange(100, 100 + 2 * 4, dtype=np.uint16).reshape(2, 4)
    test_tokens = np.arange(200, 200 + 2 * 4, dtype=np.uint16).reshape(2, 4)
    val_masks = np.array([[0, 1, 1, 0], [0, 1, 0, 0]], dtype=np.uint8)
    test_masks = np.array([[0, 0, 1, 1], [0, 1, 1, 1]], dtype=np.uint8)
    val_tokens.tofile(onpolicy / "val.bin")
    val_masks.tofile(onpolicy / "val.mask.bin")
    test_tokens.tofile(onpolicy / "test.bin")
    test_masks.tofile(onpolicy / "test.mask.bin")
    val_rows, val_mask = trainer.eval_rows(onpolicy, "val", run)
    test_rows, test_mask = trainer.eval_rows(onpolicy, "test", run)
    assert val_rows.tolist() == val_tokens.tolist()
    assert val_mask.tolist() == val_masks.tolist()
    assert test_rows.tolist() == test_tokens.tolist()
    assert test_mask.tolist() == test_masks.tolist()


def test_uneven_shard_plan_covers_all_prompts_once(tmp_path, monkeypatch):
    train = np.arange(1, 401, dtype=np.uint16)
    val = np.arange(1001, 1401, dtype=np.uint16)
    (tmp_path / "train.bin").write_bytes(train.tobytes())
    (tmp_path / "val.bin").write_bytes(val.tobytes())
    monkeypatch.setattr(worker, "DATA_BYTES", {"train": train.nbytes, "val": val.nbytes})
    monkeypatch.setattr(TracePrompts, "data", tmp_path)
    run = TracePrompts(
        data_bytes=(train.nbytes, val.nbytes),
        train_prompts=10,
        val_prompts=2,
        test_prompts=2,
        prompt_tokens=4,
        generate_tokens=4,
        window_tokens=8,
        shards=4,
        skip_val_rows=1,
        seed=11,
    )
    work = tmp_path / "work"
    manifest = worker.select_prompts(run, work)
    indices = []
    for shard in range(4):
        indices.extend(worker.shard_indices(manifest, shard).tolist())
    assert sorted(indices) == list(range(14))
    assert [sum(1 for i in worker.shard_indices(manifest, s) if i < 10) for s in range(4)] == [2, 3, 2, 3]


def test_acceptance_counts_requires_a_matching_prefix_and_complete_anchors():
    from workloads.adaptation import sps_xl_onpolicy_train as trainer

    hidden = torch.zeros(1, 5, 3, 4)
    teacher = torch.zeros(1, 5, 3, 4)
    # one-hot logits for token 0,1,2,3 via identity lm_head
    teacher[0, 0, :, 1] = 1.0  # complete, matches all 3 -> 3
    teacher[0, 1, :, 1] = 1.0  # partial valid, must be excluded
    teacher[0, 2, 0, 1] = 1.0  # complete, matches h1, misses h2, matches h3 -> 1
    teacher[0, 2, 2, 1] = 1.0
    teacher[0, 3, :, 2] = 1.0  # complete, matches all 3 -> 3
    teacher[0, 4, :, 1] = 1.0  # zero-valid anchor, must be excluded
    student = teacher.clone()
    student[0, 2, 0, 1] = 1.0
    student[0, 2, 1, 3] = 1.0
    student[0, 2, 2, 1] = 1.0
    valid = torch.tensor([[[True, True, True], [True, True, False],
                           [True, True, True], [True, True, True],
                           [False, False, False]]])
    counts = trainer.acceptance_counts(student, teacher, torch.eye(4), valid, 8)
    assert counts.tolist() == [0, 1, 0, 2]
    assert int(counts.sum()) == 3
