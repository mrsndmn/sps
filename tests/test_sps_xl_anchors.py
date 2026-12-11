"""Anchored drafting on the pretrained causal and SPS transformers."""

import contextlib
import json
import os
import runpy
import shlex
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from experiments.sps_xl_anchors import CHECKPOINTS, PHASES, DraftProbe
from modeling.models.full_attention_model import Model as CausalModel
from modeling.models.full_attention_model import ModelConfig as CausalConfig
from modeling.models.sps import SPSConfig, SPSModel
from orchestration.named.registry import family_runs
from workloads.adaptation import sps_xl_anchors as worker
from workloads.adaptation.slot_anchors import block_kl, teacher_states
from workloads.adaptation.sps_xl_draft import (
    COMPILE_PREFIX,
    Draft,
    document_starts,
    draft_rule,
    horizon_metrics,
    load_backbone,
    teacher_pass,
)

REPO = Path(__file__).resolve().parents[1]
SUITE = "ar-sps-qwen3-1.7b-instruct"
DIM = dict(
    vocab_size=256,
    block_size=128,
    n_layer=2,
    n_head=4,
    hidden_size=256,
    intermediate_size=768,
    norm_eps=1e-6,
    dropout=0.0,
    bias=False,
    eos_token_id=3,
    pad_token_id=4,
)
TARGETS = {
    "causal": ("modeling.models.full_attention_model", "Model", "ModelConfig"),
    "sps": ("modeling.models.sps", "SPSModel", "SPSConfig"),
}


def tiny(kind, seed=7):
    torch.manual_seed(seed)
    if kind == "causal":
        return CausalModel(CausalConfig(use_triton_full_attention=False, **DIM)).eval()
    return SPSModel(
        SPSConfig(predict_token_id=5, window_size=0, warp_specialize=False, **DIM)
    ).eval()


def rows(count=4, length=64, seed=3):
    generator = np.random.default_rng(seed)
    rows = generator.integers(6, 256, size=(count, length), dtype=np.uint16)
    if count > 1 and length > 20:
        rows[1, 20] = DIM["eos_token_id"]
    return rows


def test_draft_rule_keeps_to_the_anchor_document_and_earlier_horizons():
    anchors = torch.tensor([[10, 3]])
    starts = torch.tensor([[4, 0]])
    length, horizons = 16, 2
    index = torch.arange(length + 4)
    mask = draft_rule(anchors, starts, length, horizons)(
        torch.tensor(0), 0, torch.arange(4)[:, None], index[None, :]
    )
    real, draft = mask[:, :length], mask[:, length:]
    assert real.tolist() == [
        [0] * 4 + [1] * 7 + [0] * 5,
        [0] * 4 + [1] * 7 + [0] * 5,
        [1] * 4 + [0] * 12,
        [1] * 4 + [0] * 12,
    ]
    assert draft.tolist() == [[1, 0, 0, 0], [1, 1, 0, 0], [0, 0, 1, 0], [0, 0, 1, 1]]


def test_document_starts_follow_the_last_end_before_each_anchor():
    tokens = torch.tensor([[7, 8, 3, 9, 4, 4, 3, 5, 6, 1]])
    assert document_starts(tokens, torch.tensor([[0, 1, 3, 7]]), 3).tolist() == [[0, 0, 3, 7]]


def test_anchor_targets_stay_inside_the_anchor_document():
    row = np.array([[7, 8, 3, 9, 4, 4, 3, 5, 6, 1]], dtype=np.uint16)
    run = DraftProbe("ar", "probe", 8, 0.75, horizons=3, anchors=5, context=10)
    tokens, anchors, starts, positions, teacher, valid, labels = worker.microbatch(
        row, 0, run, torch.device("cpu"), 3
    )
    # Document ends never anchor a row; the other qualifying positions all do.
    assert sorted(anchors[0].tolist()) == [0, 1, 3, 4, 5]
    assert labels.shape == teacher.shape == valid.shape == (1, 5, 3)
    for anchor, start, reach, gold, ok in zip(
        anchors[0].tolist(),
        starts[0].tolist(),
        (teacher + 1)[0].tolist(),
        labels[0].tolist(),
        valid[0].tolist(),
        strict=True,
    ):
        assert start == (3 if anchor > 2 else 0)
        for horizon in range(3):
            target = anchor + horizon + 1
            inside = all(int(row[0, p]) != 3 for p in range(anchor + 1, target + 1))
            assert bool(ok[horizon]) == inside
            assert reach[horizon] == target and gold[horizon] == int(row[0, target])
    # A row sits at the position of the token before the one it predicts.
    assert positions.reshape(1, 5, 3)[0, 0].tolist() == [anchors[0, 0] + h for h in range(3)]


def test_join_stacks_micro_batches():
    run = DraftProbe("ar", "probe", 8, 0.75, horizons=2, anchors=3, context=10)
    joined = worker.join(
        [
            worker.microbatch(rows(2, 10), index, run, torch.device("cpu"), 3)
            for index in range(2)
        ]
    )
    assert [tuple(item.shape) for item in joined] == [
        (2, 10), (2, 3), (2, 3), (2, 6), (2, 3, 2), (2, 3, 2), (2, 3, 2)
    ]
    assert joined[0][1].tolist() == rows(2, 10)[1].tolist() and joined[5].dtype == torch.bool


def test_horizon_metrics_counts_agreement_and_text_hits():
    labels = torch.tensor([[[0, 1, 2], [3, 0, 1]]])
    teacher = torch.zeros(1, 2, 3, 7).scatter_(-1, labels[..., None], 10.0)
    student = teacher.clone()
    student[0, 0, 2] = 0.0
    student[0, 0, 2, 5] = 10.0
    valid = torch.tensor([[[True, True, True], [True, True, False]]])
    # A weight that maps each hidden state to itself makes the states logits.
    sums = horizon_metrics(student, teacher, labels, torch.eye(7), valid, chunk=2)
    assert sums[:, 4].tolist() == [2.0, 2.0, 1.0]
    assert sums[:, 1].tolist() == [2.0, 2.0, 0.0]
    assert sums[:, 2].tolist() == [2.0, 2.0, 0.0]
    assert sums[:, 3].tolist() == [2.0, 2.0, 1.0]
    assert sums[:2, 0].max() < 1e-4 and sums[2, 0] > 1.0


def test_loader_rebuilds_the_model_without_the_compile_prefix(tmp_path):
    for kind, (module, model, config) in TARGETS.items():
        original = tiny(kind)
        extra = {"predict_token_id": 5, "window_size": 0} if kind == "sps" else {"use_triton_full_attention": True}
        spec = {
            "_target_": f"{module}.{model}",
            "config": {"_target_": f"{module}.{config}", **DIM, **extra},
        }
        weights = {COMPILE_PREFIX + name: value.detach() for name, value in original.state_dict().items()}
        path = tmp_path / f"{kind}.pt"
        torch.save(dict(model=weights, config={"model": spec}, optimizer={}), path)
        loaded = load_backbone(path, torch.device("cpu"))
        for name, value in original.state_dict().items():
            assert torch.equal(loaded.state_dict()[name], value), name
        assert not any(parameter.requires_grad for parameter in loaded.parameters())
        assert not loaded.training


def test_trainable_checkpoint_round_trip(tmp_path):
    backbone = tiny("causal")
    run = DraftProbe("ar", "probe", 8, 0.75)
    draft = Draft(backbone, 3, torch.zeros(3, DIM["hidden_size"]))
    trainable = [parameter for parameter in draft.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=run.lr)
    for parameter in trainable:
        parameter.grad = torch.ones_like(parameter)
    optimizer.step()
    worker.save(tmp_path / "latest.pt", draft, optimizer, 7, run)
    restored = Draft(backbone, 3, torch.zeros(3, DIM["hidden_size"]))
    again = torch.optim.AdamW(
        [parameter for parameter in restored.parameters() if parameter.requires_grad], lr=run.lr
    )
    assert worker.restore(tmp_path / "latest.pt", restored, again, run) == 7
    for (name, parameter), (other, expected) in zip(
        restored.state_dict().items(), draft.state_dict().items(), strict=True
    ):
        assert name == other and torch.equal(parameter, expected)
    with pytest.raises(RuntimeError):
        worker.restore(tmp_path / "latest.pt", restored, again, replace(run, seed=1))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("kind", sorted(TARGETS))
def test_a_standing_row_reproduces_the_model_and_training_spares_it(kind):
    torch.manual_seed(11)
    device = torch.device("cuda")
    backbone = tiny(kind).requires_grad_(False).to(device)
    run = DraftProbe(kind, "probe", 8, 0.75, horizons=3, anchors=16, context=64)
    draft = Draft(backbone, run.horizons, worker.initial_embedding(backbone, run)).to(device)
    report = worker.sanity(backbone, draft, rows(1)[0], run, device)
    assert report["top1_agreement"] == 1.0 and report["max_logprob_drift"] < 0.05
    frozen = {name: value.detach().clone() for name, value in backbone.state_dict().items()}
    trainable = {name for name, value in draft.named_parameters() if value.requires_grad}
    assert trainable == {"embeddings"} | {f"copies.{index}.weight" for index in range(DIM["n_layer"])}
    tokens, anchors, starts, positions, teacher, valid, _ = worker.microbatch(
        rows(1), 0, run, device, DIM["eos_token_id"]
    )
    real, final = teacher_pass(backbone, tokens)
    hidden = draft(positions, anchors, starts, real)
    assert hidden.shape == (1, 16, 3, DIM["hidden_size"])
    loss, count = block_kl(
        hidden, teacher_states(final, teacher), backbone.lm_head.weight, valid, 8
    )
    assert count == int(valid.sum()) > 0
    loss.backward()
    names = dict(draft.named_parameters())
    assert all(names[name].grad is not None for name in trainable)
    assert all(value.grad is None for value in backbone.parameters())
    score = worker.validate(backbone, draft, rows(2, 64, seed=9), replace(run, val_rows=2), device)
    assert score["pairs"] > 0 and [item["horizon"] for item in score["per_horizon"]] == [1, 2, 3]
    for name, value in backbone.state_dict().items():
        assert torch.equal(value, frozen[name]), name


def test_corpus_keeps_whole_rows_and_checks_the_recorded_size(tmp_path, monkeypatch):
    stream = np.arange(5 * 10 + 3, dtype=np.uint16)
    stream.tofile(tmp_path / "train.bin")
    run = replace(
        DraftProbe("ar", "probe", 8, 0.75, context=10),
        data_bytes=(2 * len(stream), 2 * len(stream)),
    )
    monkeypatch.setattr(worker.DraftProbe, "data", tmp_path)
    (tmp_path / "val.bin").write_bytes((tmp_path / "train.bin").read_bytes())
    whole = worker.corpus(run, "train")
    assert whole.shape == (5, 10) and whole.dtype == np.uint16
    assert whole[4].tolist() == list(range(40, 50))
    assert worker.corpus(run, "val").shape == (5, 10)
    with pytest.raises(ValueError):
        worker.corpus(replace(run, data_bytes=(2 * len(stream) - 2, 2 * len(stream))), "train")


def test_family_lists_both_arms_on_two_nodes():
    runs = family_runs("sps-xl-anchors")
    assert sorted(runs) == sorted((arm, phase) for arm in CHECKPOINTS for phase, *_ in PHASES)
    assert all((REPO / run.script).is_file() for run in runs.values())
    table = {(run.arm, run.phase): run for run in DraftProbe.experiment_configs()}
    assert all((run.nodes, run.gpus, run.batch, run.group) == (2, 4, 64, 4) for run in table.values())
    assert all((run.horizons, run.anchors, run.interval) == (8, 128, 25) for run in table.values())
    assert (table["ar", "probe"].steps, table["ar", "train"].steps) == (8, 300)
    assert table["ar", "probe"].timeout_hours < table["ar", "train"].timeout_hours <= 2.0
    assert table["sps", "train"].checkpoint.name.startswith("ckpt_tokens_20000145408")
    assert table["ar", "train"].checkpoint.name.startswith("ckpt_tokens_30826954752")


@pytest.mark.parametrize("arm", sorted(CHECKPOINTS))
@pytest.mark.parametrize("phase", [phase for phase, *_ in PHASES])
def test_native_preview_matches_the_named_launcher(arm, phase):
    native = preview(
        "scripts/adaptation/sps_xl_anchors.py", arm, phase, "--dry",
        env=dict(os.environ, SPS_EXPERIMENT_SUITE=SUITE),
    )
    named = preview(
        "scripts/run_train_jobs.py", "--experiment", f"sps-xl-anchors/{arm}", "--phase", phase, "--dry"
    )
    assert native == named
    payload = native["payload"]
    outputs = {(run.arm, run.phase): run.output for run in DraftProbe.experiment_configs()}
    assert native["output_dir"] == str(outputs[arm, phase])
    # One MPI process per GPU on both nodes; the wrapper provides the rendezvous.
    assert payload["instance_type"] == "a100.2gpu"
    assert (payload["n_workers"], payload["processes_per_worker"]) == (2, 2)
    assert payload["env_variables"]["SPS_MPI_NODES"] == "2"
    assert payload["env_variables"]["SPS_MPI_GPUS_PER_NODE"] == "2"
    assert "torch.distributed.run" not in payload["script"]
    command = shlex.split(shlex.split(payload["script"])[-1])
    worker_args = command[command.index("scripts/adaptation/sps_xl_anchors.py") + 1 :]
    assert worker_args == [arm, phase, "--worker", "train"]


def test_full_run_requires_the_probe_of_its_own_arm(tmp_path, monkeypatch):
    from orchestration import mlspace_launch as jobs

    monkeypatch.setattr(DraftProbe, "root", tmp_path)
    monkeypatch.setenv("SPS_EXPERIMENT_SUITE", SUITE)
    table = {(run.arm, run.phase): run for run in DraftProbe.experiment_configs()}
    table["sps", "probe"].output.mkdir(parents=True)

    class Submitted(Exception):
        pass

    monkeypatch.setattr(jobs, "submission_lock", contextlib.nullcontext)
    monkeypatch.setattr(jobs.SubmissionBatch, "submit", lambda *a, **k: (_ for _ in ()).throw(Submitted))

    def launch(arm, phase):
        monkeypatch.setattr(sys, "argv", ["sps_xl_anchors.py", arm, phase])
        with pytest.raises((RuntimeError, Submitted)) as caught:
            runpy.run_path(str(REPO / "scripts/adaptation/sps_xl_anchors.py"), run_name="__main__")
        return caught.value

    assert "probe.json" in str(launch("sps", "train"))
    (table["sps", "probe"].output / "probe.json").write_text("{}")
    assert isinstance(launch("sps", "train"), Submitted)
    # The other arm's probe does not open the gate.
    assert "probe.json" in str(launch("ar", "train"))


def preview(*args, env=None):
    out = subprocess.check_output(
        [sys.executable, *args], text=True, env=env, cwd=REPO, stderr=subprocess.DEVNULL
    )
    return json.loads(out[out.index("{") :])
