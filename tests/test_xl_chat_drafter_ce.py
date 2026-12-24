"""The CE loss of the chat drafters and the family that trains it."""
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

import pytest
import torch
from torch.nn import functional as F

from experiments.xl_chat_drafter import ChatDraftTrain, XlChatDrafter
from experiments.xl_chat_drafter_ce import XlChatDrafterCE
from orchestration.named.registry import family_runs
from workloads.adaptation.slot_anchors import block_ce
from workloads.adaptation.sps_xl_onpolicy_train import identity

REPO = Path(__file__).resolve().parents[1]
SUITE = "ar-sps-qwen3-1.7b-instruct"


def preview(*args, env=None):
    out = subprocess.check_output(
        [sys.executable, *args], text=True, env=env, cwd=REPO, stderr=subprocess.DEVNULL
    )
    return json.loads(out[out.index("{") :])


def _flat(student, labels, valid, decay):
    """Reference: CE of every valid pair, averaged with horizon weights."""
    pairs = [(b, a, h) for b, a, h in zip(*valid.nonzero(as_tuple=True))]
    weights = torch.tensor([1.0 if decay is None else decay**h for _, _, h in pairs])
    total = 0.0
    for (b, a, h), w in zip(pairs, weights.tolist()):
        total += w * F.cross_entropy(student[b, a, h].float()[None], labels[b, a, h][None]).item()
    return total / weights.sum().item()


@pytest.mark.parametrize("decay", [None, 0.8])
def test_block_ce_matches_the_pairwise_reference(decay):
    torch.manual_seed(0)
    student = torch.randn(2, 3, 4, 16, requires_grad=True)
    labels = torch.randint(0, 16, (2, 3, 4))
    valid = torch.rand(2, 3, 4) > 0.3
    valid[0, 0, 0] = True
    weight = torch.randn(16, 16)
    total, count = block_ce(student, labels, weight, valid, decay)
    reference = _flat(F.linear(student, weight), labels, valid, decay)
    assert count == int(valid.sum())
    assert float(total) / count == pytest.approx(reference, rel=1e-4)
    total.backward()
    assert torch.isfinite(student.grad).all() and student.grad[~valid].abs().sum() == 0


def test_block_ce_without_valid_pairs_joins_the_all_reduce():
    student = torch.randn(1, 2, 2, 8, requires_grad=True)
    total, count = block_ce(student, torch.zeros(1, 2, 2, dtype=torch.long), torch.randn(8, 8), torch.zeros(1, 2, 2, dtype=torch.bool))
    assert count == 0
    total.backward()
    assert student.grad is not None and student.grad.abs().sum() == 0


def test_ce_family_lists_four_h32_cells_on_two_nodes():
    configs = XlChatDrafterCE.experiment_configs()
    assert [run.name for run in configs] == ["ar-qkvon-chat-h32-ce", "sps-qkvon-chat-h32-ce", "ar-qkvon-chat-h32-cew", "sps-qkvon-chat-h32-cew", *[f"eval-{variant}-qkvon-chat-h32-{cell}" for cell in ("ce", "cew") for variant in ("ar", "sps")]]
    assert set(family_runs("xl-chat-drafter-ce")) == {(run.name, run.phase) for run in configs}
    assert not {run.name for run in configs} & {run.name for run in XlChatDrafter.experiment_configs()}
    for run in configs:
        if run.phase == "train":
            assert (run.horizons, run.anchors, run.steps, run.batch, run.gpus, run.nodes, run.loss) == (32, 32, 1500, 64, 8, 2, "ce")
            assert run.output == run.root / "draft" / run.name / "train"
        else:
            assert (run.horizons, run.anchors, run.gpus, run.nodes, run.phase) == (32, 16, 1, 1, "eval")
            assert run.output == run.root / "draft" / run.train_name / "eval512" and run.name == "eval-" + run.train_name
        assert run.horizon_decay == (0.8 if run.variant.endswith("cew") else None)
        assert run.checkpoint == run.root / "sft" / run.arm / "train" / "final.pt"
        assert identity(run)["loss"] == "ce" and identity(run)["horizon_decay"] == run.horizon_decay
    assert identity(ChatDraftTrain("ar"))["loss"] == "kl"
    with pytest.raises(ValueError):
        ChatDraftTrain("ar", loss="mse")
    with pytest.raises(ValueError):
        ChatDraftTrain("ar", horizon_decay=0.8)
    with pytest.raises(ValueError):
        ChatDraftTrain("ar", loss="ce", horizon_decay=1.5)


def test_ce_previews_match_the_named_launcher_on_eight_gpus():
    for name in ("ar-qkvon-chat-h32-ce", "sps-qkvon-chat-h32-cew"):
        native = preview("scripts/adaptation/xl_chat_sft.py", name, "train", "--dry", env=dict(os.environ, SPS_EXPERIMENT_SUITE=SUITE))
        named = preview("scripts/run_train_jobs.py", "--experiment", f"xl-chat-drafter-ce/{name}", "--phase", "train", "--dry")
        assert native == named
        payload = native["payload"]
        assert payload["instance_type"] == "a100.4gpu" and (payload["n_workers"], payload["processes_per_worker"]) == (2, 4)
        assert payload["env_variables"]["SPS_MPI_NODES"] == "2"
        command = shlex.split(shlex.split(payload["script"])[-1])
        worker_args = command[command.index("scripts/adaptation/xl_chat_sft.py") + 1 :]
        assert worker_args == [name, "train", "--worker", "train"]


def test_evaluation_rows_mask_the_answer_and_pad_with_end_of_text():
    from data.chat_template import EOS_ID, encode_prompt, encoding
    from workloads.evaluation.xl_chat_draft_eval import evaluation_rows

    enc = encoding()
    prompts = [dict(index=0, messages=[dict(role="user", content="Hello there")]), dict(index=1, messages=[dict(role="user", content="Second one")])]
    answers = {0: dict(index=0, prompt_tokens=len(encode_prompt(prompts[0]["messages"], enc)), generated_ids=[11, 12, 50259]), 1: dict(index=1, prompt_tokens=len(encode_prompt(prompts[1]["messages"], enc)), generated_ids=[13])}
    rows, masks, stats = evaluation_rows(prompts, answers, enc, 64)
    assert rows.shape == masks.shape == (2, 64) and stats["records"] == 2
    prompt_ids = encode_prompt(prompts[0]["messages"], enc)
    first = rows[0].tolist()
    assert first[: len(prompt_ids)] == prompt_ids and not any(masks[0].tolist()[: len(prompt_ids)])
    assert first[len(prompt_ids): len(prompt_ids) + 3] == answers[0]["generated_ids"] and masks[0].tolist()[len(prompt_ids): len(prompt_ids) + 3] == [1, 1, 1]
    assert first[len(prompt_ids) + 3 :] == [EOS_ID] * (64 - len(prompt_ids) - 3) and not any(masks[0].tolist()[len(prompt_ids) + 3 :])
    answers[0]["prompt_tokens"] += 1
    with pytest.raises(ValueError):
        evaluation_rows(prompts, answers, enc, 64)


def test_evaluation_rows_cut_a_full_length_answer_with_its_mask():
    from data.chat_template import EOS_ID, encode_prompt, encoding
    from workloads.evaluation.xl_chat_draft_eval import evaluation_rows

    enc = encoding()
    prompt = dict(index=0, messages=[dict(role="user", content="word " * 60)])
    prompt_tokens = len(encode_prompt(prompt["messages"], enc))
    answers = {0: dict(index=0, prompt_tokens=prompt_tokens, generated_ids=list(range(100, 100 + 200)))}
    rows, masks, _ = evaluation_rows([prompt], answers, enc, 96)
    assert rows.shape == (1, 96)
    assert masks[0].tolist() == [0] * prompt_tokens + [1] * (95 - prompt_tokens) + [0]
    assert rows[0, 95] == EOS_ID and rows[0, prompt_tokens:95].tolist() == answers[0]["generated_ids"][: 95 - prompt_tokens]


def test_eval_preview_uses_one_gpu_and_the_project_python():
    native = preview("scripts/adaptation/xl_chat_sft.py", "eval-ar-qkvon-chat-h32-cew", "eval", "--dry", env=dict(os.environ, SPS_EXPERIMENT_SUITE=SUITE))
    named = preview("scripts/run_train_jobs.py", "--experiment", "xl-chat-drafter-ce/eval-ar-qkvon-chat-h32-cew", "--phase", "eval", "--dry")
    assert native == named and native["payload"]["instance_type"] == "a100.1gpu"
    command = shlex.split(shlex.split(native["payload"]["script"])[-1])
    assert command[0].endswith("/.venv/bin/python")
    assert command[command.index("scripts/adaptation/xl_chat_sft.py") + 1 :] == ["eval-ar-qkvon-chat-h32-cew", "eval", "--worker", "eval"]
