"""Configuration, launch wiring, corpus rules and scoring for the XL chat instruction tuning."""

from dataclasses import replace
import importlib.util
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

import numpy as np
import pytest
import torch

from data.chat_template import EOS_ID, IM_END_ID, encode, encode_prompt, encoding
from experiments.xl_chat_data import ChatCorpus, XlChatData
from experiments.xl_chat_eval import MODELS, PROMPT_SETS, ChatExport, ChatGenerate, ChatLoops, XlChatEval
from experiments.xl_chat_train import ARMS, ChatSftTrain, XlChatTrain
from modeling.models.full_attention_model import Model as CausalModel
from modeling.models.full_attention_model import ModelConfig as CausalConfig
from orchestration.named.registry import family_runs
from workloads.adaptation.xl_chat_train import ChatModel, forward_logits, masked_ce, schedule
from workloads.data import xl_chat_corpus as corpus_worker
from workloads.evaluation.loops import longest_loop, record_metrics, summarize

REPO = Path(__file__).resolve().parents[1]
SUITE = "ar-sps-qwen3-1.7b-instruct"
DIM = dict(
    vocab_size=256, block_size=64, n_layer=2, n_head=4, hidden_size=64, intermediate_size=192,
    norm_eps=1e-6, dropout=0.0, eos_token_id=250, pad_token_id=255,
)


def preview(*args, env=None):
    out = subprocess.check_output(
        [sys.executable, *args], text=True, env=env, cwd=REPO, stderr=subprocess.DEVNULL
    )
    return json.loads(out[out.index("{") :])


def _cli_module():
    path = REPO / "scripts/adaptation/xl_chat_sft.py"
    spec = importlib.util.spec_from_file_location("xl_chat_sft_cli", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_three_families_list_every_stage_and_share_the_script():
    data, train, evaluation = (XlChatData.experiment_configs(), XlChatTrain.experiment_configs(), XlChatEval.experiment_configs())
    assert [type(run) for run in data] == [ChatCorpus]
    assert [(run.arm, run.phase) for run in train] == [(arm, phase) for arm in ARMS for phase in ("probe", "train")]
    assert [type(run) for run in evaluation] == [ChatExport, ChatExport, *([ChatGenerate] * 8), ChatLoops]
    assert [run.name for run in evaluation] == [
        "export-sft-ar", "export-sft-sps",
        *[f"generate-{model}-{prompts}" for model in MODELS for prompts in PROMPT_SETS],
        "loops",
    ]
    for family, runs in (("xl-chat-data", data), ("xl-chat-train", train), ("xl-chat-eval", evaluation)):
        assert set(family_runs(family)) == {(run.name, run.phase) for run in runs}
        assert all((REPO / run.script).is_file() for run in runs)
    corpus = data[0]
    assert (corpus.train_conversations, corpus.validation_conversations, corpus.loop_prompts, corpus.ood_prompts) == (150_000, 256, 512, 500)
    assert (corpus.context, corpus.max_prompt_tokens, corpus.ngram, corpus.split_salt) == (2048, 1024, 8, "xl-chat-sft-v1")
    assert corpus.output.name == "data" and corpus.root.name == "xl-chat-sft-v1"
    for arm in ARMS:
        probe, full = train[2 * ARMS.index(arm)], train[2 * ARMS.index(arm) + 1]
        assert (probe.name, full.name) == (f"{arm}-sft-probe", f"{arm}-sft")
        assert (full.batch, full.micro, full.lr, full.warmup, full.min_lr_ratio, full.epochs, full.interval) == (32, 2, 2e-5, 0.03, 0.1, 2, 500)
        assert (full.betas, full.decay, full.clip, full.gpus, full.nodes, full.probe_steps) == ((0.9, 0.95), 0.0, 1.0, 4, 1, 8)
        assert full.checkpoint.name.startswith("ckpt_tokens_30826954752" if arm == "ar" else "ckpt_tokens_20000145408")
        assert full.output == full.root / "sft" / arm / "train"
        assert probe.recipe() == full.recipe() and probe.recipe()["phase"] == "train"
    generate = next(run for run in evaluation if isinstance(run, ChatGenerate) and run.model == "base-sps")
    assert generate.export.name == "sps" and generate.export.parent.name == "exports"
    assert generate.export.parent.parent.name == "sps-xl-onpolicy-v1"
    assert (generate.max_tokens, generate.concurrency, generate.context) == (1024, 512, 2048)
    sft = next(run for run in evaluation if isinstance(run, ChatGenerate) and run.model == "sft-ar" and run.prompts == "no-robots")
    assert sft.export == sft.root / "exports" / "sft-ar" and sft.prompts_file.name == "prompts-no-robots.jsonl"
    assert sft.output == sft.root / "generations" / "sft-ar" / "no-robots"
    export = evaluation[0]
    assert export.checkpoint == export.root / "sft" / "ar" / "train" / "final.pt" and export.arm == "ar"
    loops = evaluation[-1]
    assert (loops.min_loop_tokens, loops.copies, loops.loop_rate_target, loops.stop_rate_target) == (24, 3, 0.10, 0.90)
    with pytest.raises(ValueError):
        ChatSftTrain("ar", "probe", batch=30)
    with pytest.raises(ValueError):
        ChatGenerate("base-qwen", "smoltalk")


def test_requirements_gate_each_stage():
    cli = _cli_module()
    runs = {(run.name, run.phase): run for family in (XlChatData, XlChatTrain, XlChatEval) for run in family.experiment_configs()}
    assert cli.requirements(runs["corpus", "prepare"], runs) == []
    probe = runs["ar-sft-probe", "probe"]
    assert cli.requirements(probe, runs) == [(probe.data_dir, "manifest.json"), (probe.checkpoint.parent, probe.checkpoint.name)]
    full = runs["sps-sft", "train"]
    assert cli.requirements(full, runs) == [
        (full.data_dir, "manifest.json"), (full.checkpoint.parent, full.checkpoint.name),
        (full.root / "sft" / "sps" / "probe", "probe.json"),
    ]
    export = runs["export-sft-ar", "export"]
    assert cli.requirements(export, runs) == [(export.checkpoint.parent, export.checkpoint.name)]
    generate = runs["generate-sft-sps-smoltalk", "generate"]
    assert cli.requirements(generate, runs) == [
        (generate.prompts_file.parent, generate.prompts_file.name), (generate.export, "export.json"), (generate.export, "model.safetensors"),
    ]
    loops = runs["loops", "loops"]
    assert cli.requirements(loops, runs) == [
        (loops.root / "generations" / model / prompts, "done.json") for model in MODELS for prompts in PROMPT_SETS
    ]


def test_native_preview_matches_named_launcher():
    for family, name, phase, gpus in (
        ("xl-chat-data", "corpus", "prepare", 1),
        ("xl-chat-train", "ar-sft-probe", "probe", 4),
        ("xl-chat-eval", "export-sft-ar", "export", 1),
        ("xl-chat-eval", "generate-base-ar-smoltalk", "generate", 1),
        ("xl-chat-eval", "loops", "loops", 1),
    ):
        native = preview("scripts/adaptation/xl_chat_sft.py", name, phase, "--dry", env=dict(os.environ, SPS_EXPERIMENT_SUITE=SUITE))
        named = preview("scripts/run_train_jobs.py", "--experiment", f"{family}/{name}", "--phase", phase, "--dry")
        assert native == named
        assert native["payload"]["instance_type"] == ("a100.4gpu" if gpus == 4 else "a100.1gpu")
        command = shlex.split(shlex.split(native["payload"]["script"])[-1])
        if phase == "generate":
            assert command[0].endswith("/vllm-runtime/python")
        elif phase == "probe":
            assert command[:4] == [str(REPO / ".venv/bin/python"), "-m", "torch.distributed.run", "--standalone"]
        else:
            assert command[0].endswith("/.venv/bin/python")
        worker_args = command[command.index("scripts/adaptation/xl_chat_sft.py") + 1 :]
        action = {"prepare": "prepare", "probe": "train", "export": "export", "generate": "generate", "loops": "loops"}[phase]
        assert worker_args == [name, phase, "--worker", action]


def _corpus_rows(count, groups, start_tokens=100):
    inspected = [dict(reason="too_long") for _ in range(2)]
    users = [[], []]
    for index in range(count):
        inspected.append(dict(reason=None, tokens=start_tokens + index, supervised=(start_tokens + index) // 2, prompt_tokens=20, group=groups[index % len(groups)], conversation=f"conv{index % (count - 10):03d}"))
        users.append([f"user text number {index} with enough words to form ngrams here"])
    return inspected, users


def test_corpus_selects_deduplicates_and_decontaminates():
    run = ChatCorpus(loop_prompts=3, validation_conversations=2, train_conversations=6, heldout_fraction=0.3)
    inspected, users = _corpus_rows(60, [f"group{index}" for index in range(40)])
    chosen = corpus_worker.select(inspected, users, [], run)
    heldout = {index for index, row in enumerate(inspected) if row["reason"] is None and corpus_worker.split_value(row["group"], run.split_salt) < 0.3}
    assert set(chosen["loop"]) | set(chosen["validation"]) <= heldout
    assert not heldout & set(chosen["train"])
    assert not set(chosen["loop"]) & set(chosen["validation"])
    assert (len(chosen["loop"]), len(chosen["validation"]), len(chosen["train"])) == (3, 2, 6)
    train_conversations = [inspected[index]["conversation"] for index in chosen["train"]]
    assert train_conversations == sorted(train_conversations) and len(set(train_conversations)) == 6
    shared = "alpha beta gamma delta epsilon zeta eta theta " * 2
    inspected.append(dict(reason=None, tokens=90, supervised=45, prompt_tokens=10, group="fresh", conversation="000shared"))
    users.append([shared])
    extra = corpus_worker.select(inspected, users, [shared], replace(run, train_conversations=10))
    assert "000shared" not in [inspected[index]["conversation"] for index in extra["train"]]
    assert extra["contaminated"] == 1 and len(extra["train"]) == 10
    with pytest.raises(RuntimeError):
        corpus_worker.select(inspected, users, [], replace(run, loop_prompts=10**6))


def test_corpus_packs_conversations_with_end_of_text_and_masks_assistant_tokens():
    enc = encoding()
    conversation = encode([dict(role="user", content="Hi there friend"), dict(role="assistant", content="Hello!")], enc)
    context = 2 * (len(conversation[0]) + 1) + 4
    tokens, masks = corpus_worker.pack([conversation] * 3, context)
    assert tokens.shape == masks.shape == (2, context) and tokens.dtype == np.uint16 and masks.dtype == np.uint8
    first = tokens[0].tolist()
    expected = [*conversation[0], EOS_ID, *conversation[0], EOS_ID]
    assert first[: len(expected)] == expected
    assert first[len(expected) :] == [EOS_ID] * (context - len(expected))
    supervised = [token for token, flag in zip(conversation[0], conversation[1]) if flag]
    assert [token for token, flag in zip(first, masks[0].tolist()) if flag] == supervised * 2
    assert IM_END_ID in supervised and not any(masks[0].tolist()[len(expected) :])
    assert masks[1].sum() == sum(conversation[1])
    with pytest.raises(ValueError):
        corpus_worker.pack([(list(range(context + 8)), [0] * (context + 8))], context)


def test_inspection_rejects_malformed_and_long_conversations():
    enc = encoding()
    good = [dict(role="user", content="One two three"), dict(role="assistant", content="Four five six seven")]
    ids, mask = encode(good, enc)
    seen = corpus_worker.inspect_conversation(good, enc, 2048)
    assert seen["reason"] is None and seen["tokens"] == len(ids) + 1 and seen["supervised"] == sum(mask)
    assert seen["prompt_tokens"] == len(encode(good[:-1], enc, add_generation_prompt=True)[0])
    assert corpus_worker.inspect_conversation(good, enc, 8)["reason"] == "too_long"
    assert corpus_worker.inspect_conversation([dict(role="user", content=None), dict(role="assistant", content="x")], enc, 2048)["reason"] == "invalid"
    assert corpus_worker.inspect_conversation([dict(role="assistant", content="x")], enc, 2048)["reason"] == "invalid"


def test_loop_detector_finds_exact_periodic_suffixes():
    assert longest_loop([1, 2, 3, 4] * 7) == (28, 4)
    assert longest_loop(list(range(30)) + [7, 8] * 20) == (40, 2)
    assert longest_loop(list(range(40))) == (0, 0)
    assert longest_loop([5] * 50) == (50, 1)
    assert longest_loop([1, 2] * 10) == (0, 0)
    summary = summarize([record_metrics(list(range(30)) + [7, 8] * 20), record_metrics(list(range(100)))])
    assert summary["loop_rate"] == 0.5 and summary["loop_token_share"] == pytest.approx(40 / 170)
    assert summary["period_buckets"] == {"2-5": 1} and summary["records"] == 2
    assert summarize([]) == dict(records=0)


def test_check_probe_compares_the_written_recipe_and_corpus(tmp_path, monkeypatch):
    from data.chat_template import template_digest
    from workloads.adaptation.xl_chat_train import CORPUS_FILES, check_probe
    from workloads.evaluation.paper_benchmarks import digest, write_json

    data = tmp_path / "data"
    data.mkdir()
    for name in CORPUS_FILES:
        (data / name).write_bytes(name.encode())
    monkeypatch.setattr(ChatSftTrain, "root", tmp_path)
    monkeypatch.setattr(ChatSftTrain, "data_dir", property(lambda self: data))
    run = ChatSftTrain("ar", "train")
    probe = tmp_path / "sft" / "ar" / "probe"
    probe.mkdir(parents=True)
    write_json(probe / "probe.json", dict(recipe=run.recipe(), template_digest=template_digest(), data_sha256={name: digest(data / name) for name in CORPUS_FILES}))
    assert check_probe(run)["recipe"]["betas"] == [0.9, 0.95]
    write_json(probe / "probe.json", dict(recipe=replace(run, lr=1e-5).recipe(), template_digest=template_digest(), data_sha256={name: digest(data / name) for name in CORPUS_FILES}))
    with pytest.raises(RuntimeError):
        check_probe(run)
    write_json(probe / "probe.json", dict(recipe=run.recipe(), template_digest=template_digest(), data_sha256={name: "stale" for name in CORPUS_FILES}))
    with pytest.raises(RuntimeError):
        check_probe(run)


def test_generation_allows_no_predict_token_and_survives_a_torn_record(tmp_path):
    from data.chat_template import EOS_ID, IM_END_ID, PREDICT_TOKEN_ID
    from workloads.evaluation.xl_chat_eval import ALLOWED_TOKENS, records

    assert PREDICT_TOKEN_ID not in ALLOWED_TOKENS and {EOS_ID, IM_END_ID} <= set(ALLOWED_TOKENS)
    assert len(ALLOWED_TOKENS) == IM_END_ID + 1 - 1
    path = tmp_path / "records.jsonl"
    path.write_text('{"index": 0}\n{"index": 1}\n{"index": 2\n')
    assert [row["index"] for row in records(path)] == [0, 1]
    path.write_text('{"index": 0}\n{"index": 1\n{"index": 2}\n')
    with pytest.raises(json.JSONDecodeError):
        records(path)
    # Unicode line separators inside a JSON string are text, not record boundaries.
    path.write_text('{"index": 0, "text": "a b c\x85d"}\n{"index": 1}\n')
    assert [row["index"] for row in records(path)] == [0, 1]


def test_out_of_distribution_prompts_must_fit_the_generation_budget():
    enc = encoding()
    short = [[dict(role="user", content="Hello there, how are you today?")]]
    long = [[dict(role="user", content="word " * 4000)]]
    kept, dropped = corpus_worker.fit_prompts(short + long, enc, 1024)
    assert kept == short and dropped == 1


def test_drafter_family_lists_traces_packs_and_trainings():
    from experiments.xl_chat_drafter import ChatDraftEval, ChatDraftTrain, ChatTracePack, ChatTracePrompts, ChatTraceShard, XlChatDrafter
    from workloads.data import xl_chat_traces as worker

    configs = XlChatDrafter.experiment_configs()
    assert [type(run) for run in configs] == [ChatTracePrompts, *([ChatTraceShard] * 16), ChatTracePack, ChatTracePack, *([ChatDraftTrain] * 4), *([ChatDraftEval] * 4)]
    assert [run.name for run in configs] == ["select", *[f"trace-{variant}-{index}" for variant in ("ar", "sps") for index in range(8)], "pack-ar", "pack-sps", "ar-qkvon-chat", "sps-qkvon-chat", "ar-qkvon-chat-h32", "sps-qkvon-chat-h32", *[f"eval-{variant}-qkvon-chat{suffix}" for variant in ("ar", "sps") for suffix in ("", "-h32")]]
    assert set(family_runs("xl-chat-drafter")) == {(run.name, run.phase) for run in configs}
    assert all((REPO / run.script).is_file() for run in configs)
    select = configs[0]
    assert (select.train_prompts, select.heldout_prompts, select.shards, select.max_prompt_tokens) == (150_000, 64, 8, 1024)
    shard = next(run for run in configs if isinstance(run, ChatTraceShard) and run.name == "trace-sps-3")
    assert (shard.export, shard.prompts_file.parent.name, shard.output.name, shard.output.parent.name) == (shard.root / "exports" / "sft-sps", "prompts", "shard-3", "sps")
    pack = next(run for run in configs if isinstance(run, ChatTracePack) and run.name == "pack-ar")
    assert pack.output == pack.root / "data-onpolicy-chat" / "ar" and len(pack.shard_outputs) == 8
    for variant in ("ar", "sps"):
        train = next(run for run in configs if isinstance(run, ChatDraftTrain) and run.arm == variant)
        assert (train.tag, train.steps, train.interval, train.epochs, train.batch, train.gpus, train.nodes, train.trainable, train.horizons, train.anchors) == ("chat", 1500, 250, 4, 64, 4, 1, "qkvon", 8, 128)
        assert train.checkpoint == train.root / "sft" / variant / "train" / "final.pt"
        assert train.data_dir == train.root / "data-onpolicy-chat" / variant
        assert train.output == train.root / "draft" / f"{variant}-qkvon-chat" / "train"
        assert [name for name, _ in train.evaluation_sets] == ["onpolicy", "corpus"]
        wide = next(run for run in configs if isinstance(run, ChatDraftTrain) and run.name == f"{variant}-qkvon-chat-h32")
        assert (wide.horizons, wide.anchors, wide.steps, wide.batch, wide.gpus, wide.nodes, wide.variant) == (32, 32, 1500, 64, 8, 2, "h32")
        assert wide.horizons * wide.anchors == train.horizons * train.anchors
        assert wide.output == wide.root / "draft" / f"{variant}-qkvon-chat-h32" / "train" and wide.data_dir == train.data_dir
    with pytest.raises(ValueError):
        ChatTraceShard("ar", 8)
    cli = _cli_module()
    runs = {(run.name, run.phase): run for run in configs}
    assert cli.requirements(runs["select", "select"], runs) == [(select.root / "data", "manifest.json"), (select.root / "data", "prompts.jsonl")]
    trace = runs["trace-ar-0", "trace"]
    assert cli.requirements(trace, runs) == [
        (trace.prompts_file.parent, "prompts.jsonl"), (trace.export, "export.json"), (trace.export, "model.safetensors"),
    ]
    pack_sps = runs["pack-sps", "pack"]
    assert cli.requirements(pack_sps, runs) == [
        (pack_sps.prompts_file.parent, "prompts.jsonl"), *((path, "done.json") for path in pack_sps.shard_outputs),
    ]
    train = runs["sps-qkvon-chat", "train"]
    assert cli.requirements(train, runs) == [(train.data_dir, "manifest.json"), (train.checkpoint.parent, "final.pt")]
    evaluation = runs["eval-ar-qkvon-chat-h32", "eval"]
    assert cli.requirements(evaluation, runs) == [
        (evaluation.prompts_file.parent, "prompts.jsonl"), (evaluation.generations, "done.json"),
        (evaluation.draft.parent, "final.pt"), (evaluation.checkpoint.parent, "final.pt"),
    ]
    assert evaluation.draft == evaluation.root / "draft" / "ar-qkvon-chat-h32" / "train" / "final.pt"
    assert evaluation.output == evaluation.root / "draft" / "ar-qkvon-chat-h32" / "eval512"
    assert (evaluation.anchors, evaluation.horizons, evaluation.gpus) == (16, 32, 1)
    assert (runs["eval-sps-qkvon-chat", "eval"].anchors, runs["eval-sps-qkvon-chat", "eval"].horizons) == (64, 8)


def test_drafter_previews_match_the_named_launcher():
    for name, phase, gpus, action in (("select", "select", 1, "select"), ("trace-ar-0", "trace", 1, "trace"), ("pack-ar", "pack", 1, "pack"), ("ar-qkvon-chat", "train", 4, "train")):
        native = preview("scripts/adaptation/xl_chat_sft.py", name, phase, "--dry", env=dict(os.environ, SPS_EXPERIMENT_SUITE=SUITE))
        named = preview("scripts/run_train_jobs.py", "--experiment", f"xl-chat-drafter/{name}", "--phase", phase, "--dry")
        assert native == named
        assert native["payload"]["instance_type"] == ("a100.4gpu" if gpus == 4 else "a100.1gpu")
        command = shlex.split(shlex.split(native["payload"]["script"])[-1])
        worker_args = command[command.index("scripts/adaptation/xl_chat_sft.py") + 1 :]
        assert worker_args == [name, phase, "--worker", action]
        if phase == "trace":
            assert command[0].endswith("/vllm-runtime/python")
        elif phase == "train":
            assert command[:4] == [str(REPO / ".venv/bin/python"), "-m", "torch.distributed.run", "--standalone"]
        else:
            assert command[0].endswith("/.venv/bin/python")


def test_trace_prompts_skip_used_groups_and_long_prompts():
    from experiments.xl_chat_drafter import ChatTracePrompts
    from workloads.data.xl_chat_traces import choose_trace_prompts

    enc = encoding()
    messages = {
        0: [dict(role="user", content="alpha beta gamma delta epsilon zeta eta theta"), dict(role="assistant", content="x")],
        1: [dict(role="user", content="same first turn"), dict(role="assistant", content="x")],
        2: [dict(role="user", content="same first turn"), dict(role="assistant", content="y")],
        3: [dict(role="system", content="Be brief."), dict(role="user", content="other prompt entirely"), dict(role="assistant", content="z")],
        4: [dict(role="user", content="word " * 3000), dict(role="assistant", content="w")],
        5: [dict(role="user", content="fifth prompt"), dict(role="assistant", content="v")],
    }
    users = {index: [next(m["content"] for m in turns if m["role"] == "user")] for index, turns in messages.items()}
    candidates = [(0, "a"), (1, "b"), (2, "b"), (3, "c"), (4, "d"), (5, "e")]
    forbidden = corpus_worker.ngrams(users[0][0], 8)
    chosen = choose_trace_prompts(candidates, users.get, messages.get, forbidden, enc, ChatTracePrompts(train_prompts=1, heldout_prompts=1))
    # 0 is contaminated, 2 repeats the group of 1, 4 is too long: the groups b, c and e remain.
    assert [(c["index"], c["group"], c["split"], c["shard"]) for c in chosen] == [(0, "b", "val", 0), (1, "c", "test", 1), (2, "e", "train", 2)]
    assert chosen[0]["messages"][0]["content"] == "same first turn"
    assert chosen[1]["messages"][0]["role"] == "system" and chosen[1]["messages"][-1]["content"] == "other prompt entirely"
    assert all(record["messages"][-1]["role"] == "user" for record in chosen)
    # A group the SFT corpus trained on is never reused, even through a clean sibling conversation.
    reused = choose_trace_prompts(candidates, users.get, messages.get, set(), enc, ChatTracePrompts(train_prompts=0, heldout_prompts=1), used_groups={"b", "c"})
    assert [record["group"] for record in reused] == ["a", "e"]
    with pytest.raises(RuntimeError):
        choose_trace_prompts(candidates, users.get, messages.get, forbidden, enc, ChatTracePrompts(train_prompts=5, heldout_prompts=1))


def test_traces_pack_prompt_and_answer_with_mask_on_the_answer():
    from workloads.data.xl_chat_traces import pack_traces

    enc = encoding()
    prompt_records = [
        dict(index=0, split="train", messages=[dict(role="user", content="Hello there")]),
        dict(index=1, split="train", messages=[dict(role="user", content="Second question here")]),
        dict(index=2, split="val", messages=[dict(role="user", content="Val question")]),
    ]
    answers = {0: [11, 12, EOS_ID], 1: [13, 14, 15], 2: [16, 17]}
    records_by_index = {index: dict(index=index, prompt_tokens=len(encode_prompt(p["messages"], enc)), generated_ids=answers[index]) for index, p in enumerate(prompt_records)}
    packed = pack_traces(prompt_records, records_by_index, enc, 64)
    tokens, masks = packed["train"]
    assert tokens.shape[0] == 1 and masks.shape == tokens.shape == (1, 64)
    first = tokens[0].tolist()
    prompt0 = encode_prompt(prompt_records[0]["messages"], enc)
    assert first[: len(prompt0)] == prompt0 and not any(masks[0].tolist()[: len(prompt0)])
    assert first[len(prompt0): len(prompt0) + 3] == answers[0] and masks[0].tolist()[len(prompt0): len(prompt0) + 3] == [1, 1, 1]
    assert first[len(prompt0) + 3] == EOS_ID and masks[0].tolist()[len(prompt0) + 3] == 0
    assert packed["val"][0].shape[0] == 1 and packed["test"][0].shape[0] == 0
    records_by_index[0]["prompt_tokens"] += 1
    with pytest.raises(ValueError):
        pack_traces(prompt_records, records_by_index, enc, 64)


def test_masked_ce_matches_a_reference_and_the_causal_model_trains():
    torch.manual_seed(0)
    model = CausalModel(CausalConfig(use_triton_full_attention=False, **DIM))
    tokens = torch.randint(0, 200, (2, 32))
    mask = torch.zeros(2, 32, dtype=torch.long)
    mask[:, 10:20] = 1
    logits = forward_logits(model, tokens)
    assert logits.shape == (2, 31, DIM["vocab_size"])
    ce, count = masked_ce(logits, tokens, mask)
    reference = torch.nn.functional.cross_entropy(logits[:, 9:19].reshape(-1, DIM["vocab_size"]).float(), tokens[:, 10:20].reshape(-1), reduction="sum")
    assert count == 20 and torch.allclose(ce, reference)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    scheduler = schedule(optimizer, 2, 10, 0.1)
    factors = [scheduler.lr_lambdas[0](step) for step in range(11)]
    assert factors[0] == 0.5 and factors[1] == 1.0 and factors[9] > 0.1 and abs(factors[10] - 0.1) < 1e-9
    before = float(ce)
    for _ in range(3):
        optimizer.zero_grad()
        loss, _ = masked_ce(ChatModel(model)(tokens), tokens, mask)
        loss.backward()
        optimizer.step()
    after, _ = masked_ce(forward_logits(model, tokens), tokens, mask)
    assert torch.isfinite(after) and float(after) < before
