"""Configuration shape, shard assignment, acceptance rule and pack invariants."""

from collections import Counter, deque
from dataclasses import replace
import importlib.util
import json
import os
from pathlib import Path
import runpy
import shlex
import subprocess
import sys

import pytest

from experiments.qwen_slot_onpolicy import (
    ONPOLICY_DATA_SHA,
    BaselineShortEval,
    OnpolicyShort,
    OnpolicyTrain,
    QwenSlotOnpolicy,
    TracePack,
    TraceSelect,
    TraceShard,
)
from orchestration.named.registry import family_runs
from workloads.adaptation import nemotron_corpus as corpus
from workloads.adaptation import nemotron_traces as traces
from workloads.evaluation.paper_benchmarks import digest


def turn(role, content):
    return {"role": role, "content": content}


REPO = Path(__file__).resolve().parents[1]
SUITE = "ar-sps-qwen3-1.7b-instruct"


def preview(*args, env=None):
    out = subprocess.check_output(
        [sys.executable, *args], text=True, env=env, cwd=REPO, stderr=subprocess.DEVNULL
    )
    return json.loads(out[out.index("{") :])


def _cli_module():
    path = REPO / "scripts/adaptation/qwen_slot_onpolicy.py"
    spec = importlib.util.spec_from_file_location("qwen_slot_onpolicy_cli", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Characters:
    """Tokenizer stand-in: one token per character and the non-thinking Qwen3 rendering."""

    chat_template = "characters"

    def apply_chat_template(
        self, messages, tokenize=False, add_generation_prompt=False, enable_thinking=False
    ):
        text, last = "", len(messages) - 1
        for index, message in enumerate(messages):
            body = message["content"]
            if message["role"] == "assistant" and index == last:
                body = corpus.EMPTY_THINKING + body
            text += f"<|im_start|>{message['role']}\n{body}<|im_end|>\n"
        return text

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        assert not add_special_tokens and return_offsets_mapping
        return dict(
            input_ids=list(range(len(text))),
            offset_mapping=[(index, index + 1) for index in range(len(text))],
        )


def test_configuration_shape_and_selection_imports():
    configs = QwenSlotOnpolicy.experiment_configs()
    assert [type(run) for run in configs] == [
        TraceSelect,
        *([TraceShard] * 8),
        TracePack,
        OnpolicyShort,
        OnpolicyTrain,
        BaselineShortEval,
    ]
    assert {run.name for run in configs} == {
        "select",
        "pack",
        "distinct_causal",
        "baseline-short",
        *[f"shard-{i}" for i in range(8)],
    }
    short = configs[10]
    assert isinstance(short, OnpolicyShort)
    assert (short.config, short.nodes, short.gpus, short.steps) == ("distinct_causal", 4, 16, 300)
    assert (short.interval, short.batch, short.epochs, short.val_rows) == (50, 128, 1, 32)
    assert short.data_sha == ONPOLICY_DATA_SHA and len(short.data_sha) == 6
    assert short.data.name == "data-onpolicy"
    assert short.steps * short.batch <= short.epochs * 385_882
    assert [name for name, _ in short.evaluation_sets] == ["onpolicy", "corpus"]
    assert short.evaluation_sets[0][1].name == "data-onpolicy"
    assert short.evaluation_sets[1][1].name == "data"
    assert short.output.name == "short"
    assert (short.embeddings, short.mask, short.trainable) == ("distinct", "causal", "qkv")
    full = configs[11]
    assert isinstance(full, OnpolicyTrain)
    assert (full.config, full.phase, full.nodes, full.gpus, full.steps) == (
        "distinct_causal", "train", 4, 16, 7374
    )
    assert (full.interval, full.epochs, full.timeout_hours) == (1000, 3, 96.0)
    assert full.steps * full.batch <= full.epochs * 385_882
    assert full.output.name == "train"
    baseline = configs[12]
    assert isinstance(baseline, BaselineShortEval)
    assert baseline.checkpoint.name == "final.pt"
    assert baseline.checkpoint.parent.name == "short"
    assert [name for name, _ in baseline.evaluation_sets] == ["onpolicy", "corpus"]
    assert baseline.output.name == "baseline-short-eval"
    select = configs[0]
    assert select.limits == (200_000, 200_000, 175_000)
    assert select.reserve == 400_000
    assert select.hash_salt == "orthrus-qwen3-1.7b-selection"
    assert select.output.name == "prompts"
    assert select.dataset == "nvidia/Nemotron-Post-Training-Dataset-v2"
    # The on-policy prompts reuse the corpus selection salts and limits verbatim.
    assert configs[0].limits == TracePack().limits
    assert configs[0].hash_salt == "orthrus-qwen3-1.7b-selection"
    assert TracePack().train_rows * TracePack().context == 966_557_696
    assert TraceShard(3).name == "shard-3"
    assert TraceShard(3).output.name == "shard-3"


def test_named_launcher_wires_every_phase():
    launches = {(run.name, run.phase): run for run in family_runs("qwen-slot-onpolicy").values()}
    assert set(launches) == {
        ("select", "select"),
        ("pack", "pack"),
        ("distinct_causal", "short"),
        ("distinct_causal", "train"),
        ("baseline-short", "eval"),
        *((f"shard-{i}", "trace") for i in range(8)),
    }
    assert launches["select", "select"].script == "scripts/adaptation/qwen_slot_onpolicy.py"
    assert launches["select", "select"].args == ("select", "select")
    assert launches["pack", "pack"].args == ("pack", "pack")
    assert launches["distinct_causal", "short"].args == ("distinct_causal", "short")
    assert launches["distinct_causal", "train"].args == ("distinct_causal", "train")
    assert launches["baseline-short", "eval"].args == ("baseline-short", "eval")


def test_acceptance_rule():
    assert traces.acceptance("answer", "stop") is None
    assert traces.acceptance("answer", "length") == "truncated"
    assert traces.acceptance("", "stop") == "empty_or_malformed"
    assert traces.acceptance("   ", "stop") == "empty_or_malformed"
    assert traces.acceptance("<think>no</think>", "stop") == "empty_or_malformed"
    assert traces.acceptance("has <| marker", "stop") == "empty_or_malformed"


def test_select_split_writes_contiguous_shards(tmp_path, monkeypatch):
    from workloads.adaptation.nemotron_corpus import Selected

    monkeypatch.setattr(traces, "_download", lambda data: {d: [] for d in corpus.DOMAINS})
    monkeypatch.setattr(corpus, "conversations", lambda paths: iter(()))
    calls = []

    def fake_select(items, limit, salt):
        domain = corpus.DOMAINS[len(calls)]
        calls.append(domain)
        return [
            Selected(0, i, f"{domain}-{i}", [turn("user", f"Q{i}"), turn("assistant", f"A{i}")], f"g-{i}")
            for i in range(limit)
        ], Counter()

    monkeypatch.setattr(corpus, "select", fake_select)
    data = replace(TraceSelect(), limits=(3, 2, 1), reserve=2, shards=4)
    work = tmp_path / "traces" / "prompts"
    work.mkdir(parents=True)
    traces.select_split(data, work)

    assert calls == ["chat", "math", "code"]
    selection = json.loads((work / "selection.json").read_text())
    assert selection["selected"] == {"chat": 5, "math": 2, "code": 1}
    assert selection["prompts_per_shard"] == [2, 2, 2, 2]
    expected = {
        0: [("chat", "chat-0"), ("chat", "chat-1")],
        1: [("chat", "chat-2"), ("chat", "chat-3")],
        2: [("chat", "chat-4"), ("math", "math-0")],
        3: [("math", "math-1"), ("code", "code-0")],
    }
    for index, rows in expected.items():
        lines = [json.loads(line) for line in (work / f"shard-{index}.jsonl").open()]
        assert [(row["domain"], row["uuid"]) for row in lines] == rows
        assert all(row["messages"] == [turn("user", f"Q{row['uuid'].split('-')[1]}")] for row in lines)


def _write_records(root, index, records):
    directory = root / "traces" / f"shard-{index}"
    directory.mkdir(parents=True)
    (directory / "records.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in records)
    )
    (directory / "done.json").write_text("{}")


def _serial_encode(tokenizer, items, workers):
    return [corpus.encode(tokenizer, item.messages) for item in items]


def test_pack_verifies_prompt_and_writes_the_corpus(tmp_path, monkeypatch):
    import transformers

    monkeypatch.setattr(TracePack, "root", tmp_path)
    tokenizer = Characters()
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: tokenizer)
    monkeypatch.setattr(corpus, "encode_all", _serial_encode)

    records = []
    for i in range(6):
        messages = [turn("user", "Q" * 20 + str(i)), turn("assistant", "A" * 20 + str(i))]
        prompt_text = tokenizer.apply_chat_template(
            messages[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        records.append(
            dict(
                uuid=f"u{i}",
                domain="chat",
                order=i,
                prompt_sha256=traces._sha256(prompt_text),
                finish_reason="stop",
                rejected=None,
                generated_ids=list(range(20)),
                messages=messages,
            )
        )
    _write_records(tmp_path, 0, records)

    run = replace(
        TracePack(),
        shards=1,
        limits=(6, 0, 0),
        reserve=0,
        context=16,
        train_rows=2,
        holdout_rows=1,
        train_fraction=0.5,
        val_boundary=0.75,
    )
    work = tmp_path / "data-onpolicy"
    work.mkdir(parents=True)
    manifest = traces.pack(run, work)

    for split in corpus.SPLITS:
        token_bytes = (work / f"{split}.bin").stat().st_size
        mask_bytes = (work / f"{split}.mask.bin").stat().st_size
        assert token_bytes == 4 * mask_bytes
        assert token_bytes % (4 * run.context) == 0
        assert manifest["sha256"][split] == digest(work / f"{split}.bin")
        assert manifest["sha256"][f"{split}.mask"] == digest(work / f"{split}.mask.bin")
    assert manifest["rows"]["train"] == 2
    assert manifest["shortfall_tokens"] == 0
    assert manifest["rejected"] == {}
    assert manifest["response_lengths"]["chat"]["count"] == 6


def test_pack_rejects_a_prompt_mismatch(tmp_path, monkeypatch):
    import transformers

    monkeypatch.setattr(TracePack, "root", tmp_path)
    tokenizer = Characters()
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: tokenizer)
    monkeypatch.setattr(corpus, "encode_all", _serial_encode)

    messages = [turn("user", "Q" * 20), turn("assistant", "A" * 20)]
    records = [
        dict(
            uuid="u0",
            domain="chat",
            order=0,
            prompt_sha256="deadbeef",
            finish_reason="stop",
            rejected=None,
            generated_ids=[65],
            messages=messages,
        )
    ]
    _write_records(tmp_path, 0, records)
    run = replace(TracePack(), shards=1, limits=(1, 0, 0), reserve=0, context=16)
    work = tmp_path / "data-onpolicy"
    work.mkdir(parents=True)
    with pytest.raises(ValueError, match="Prompt mismatch"):
        traces.pack(run, work)


def test_pack_handles_a_rejected_last_record(tmp_path, monkeypatch):
    import transformers

    monkeypatch.setattr(TracePack, "root", tmp_path)
    tokenizer = Characters()
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: tokenizer)
    monkeypatch.setattr(corpus, "encode_all", _serial_encode)

    def make(i, rejected=False):
        messages = [turn("user", "Q" + str(i)), turn("assistant", "A" + str(i))]
        prompt_text = tokenizer.apply_chat_template(
            messages[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        return dict(
            uuid=f"u{i}",
            domain="chat",
            order=i,
            prompt_sha256=traces._sha256(prompt_text),
            finish_reason="length" if rejected else "stop",
            rejected="truncated" if rejected else None,
            generated_ids=[65],
            messages=messages,
        )

    # The last record is rejected (no `messages`); the leaked-variable bug used to
    # crash here with KeyError: 'messages'.
    records = [make(0), make(1, rejected=True)]
    _write_records(tmp_path, 0, records)
    run = replace(TracePack(), shards=1, limits=(1, 0, 0), reserve=0, context=16, train_rows=1, holdout_rows=1)
    work = tmp_path / "data-onpolicy"
    work.mkdir(parents=True)
    traces.pack(run, work)


def test_pack_keeps_rejected_ranks_as_placeholders(tmp_path, monkeypatch):
    import transformers

    monkeypatch.setattr(TracePack, "root", tmp_path)
    tokenizer = Characters()
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: tokenizer)
    monkeypatch.setattr(corpus, "encode_all", _serial_encode)

    records = []
    for i in range(5):
        messages = [turn("user", "Q" + str(i)), turn("assistant", "A" + str(i))]
        prompt_text = tokenizer.apply_chat_template(
            messages[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        rejected = i == 1
        records.append(
            dict(
                uuid=f"u{i}",
                domain="chat",
                order=i,
                prompt_sha256=traces._sha256(prompt_text),
                finish_reason="length" if rejected else "stop",
                rejected="truncated" if rejected else None,
                generated_ids=[65],
                messages=messages,
            )
        )
    _write_records(tmp_path, 0, records)

    captured = {}

    def fake_partition(data, chosen, encoded):
        captured["chosen"] = chosen
        return {split: {d: [] for d in corpus.DOMAINS} for split in corpus.SPLITS}, deque()

    monkeypatch.setattr(corpus, "partition", fake_partition)
    run = replace(TracePack(), shards=1, limits=(2, 0, 0), reserve=3, context=16, train_rows=1, holdout_rows=1)
    work = tmp_path / "data-onpolicy"
    work.mkdir(parents=True)
    traces.pack(run, work)

    chat = captured["chosen"]["chat"]
    assert len(chat) == 5
    assert chat[1] is None
    assert all(chat[i] is not None for i in (0, 2, 3, 4))


@pytest.mark.parametrize(
    "name,phase,action",
    [
        ("select", "select", "select"),
        ("shard-0", "trace", "generate"),
        ("pack", "pack", "pack"),
    ],
)
def test_native_preview_matches_the_named_launcher(name, phase, action):
    native = preview(
        "scripts/adaptation/qwen_slot_onpolicy.py",
        name,
        phase,
        "--dry",
        env=dict(os.environ, SPS_EXPERIMENT_SUITE=SUITE),
    )
    named = preview(
        "scripts/run_train_jobs.py",
        "--experiment",
        f"qwen-slot-onpolicy/{name}",
        "--phase",
        phase,
        "--dry",
    )
    assert native == named
    payload = native["payload"]
    assert payload["instance_type"] == "a100.1gpu"
    assert payload["env_variables"]["HF_HUB_DISABLE_XET"] == "1"
    outputs = {(run.name, run.phase): run.output for run in QwenSlotOnpolicy.experiment_configs()}
    assert native["output_dir"] == str(outputs[name, phase])
    command = shlex.split(shlex.split(payload["script"])[-1])
    worker_args = command[command.index("scripts/adaptation/qwen_slot_onpolicy.py") + 1 :]
    assert worker_args == [name, phase, "--worker", action]


def test_requirements_gate_phases():
    cli = _cli_module()
    runs = {(run.name, run.phase): run for run in QwenSlotOnpolicy.experiment_configs()}
    select = runs[("select", "select")]
    shard0 = runs[("shard-0", "trace")]
    pack = runs[("pack", "pack")]
    assert cli.requirements(select, runs) == []
    assert cli.requirements(shard0, runs) == [(select.output, "selection.json")]
    assert cli.requirements(pack, runs) == [
        (runs[(f"shard-{index}", "trace")].output, "done.json") for index in range(8)
    ]
    short = runs[("distinct_causal", "short")]
    full = runs[("distinct_causal", "train")]
    baseline = runs[("baseline-short", "eval")]
    assert cli.requirements(short, runs) == [(pack.output, "manifest.json")]
    assert cli.requirements(full, runs) == [(pack.output, "manifest.json")]
    assert cli.requirements(baseline, runs) == [
        (pack.output, "manifest.json"),
        (baseline.checkpoint.parent, "final.pt"),
    ]


def test_check_onpolicy_corpus_matches_manifest(tmp_path, monkeypatch):
    cli = _cli_module()
    monkeypatch.setattr(OnpolicyShort, "root", tmp_path)
    run = OnpolicyShort()
    work = tmp_path / "data-onpolicy"
    work.mkdir()
    names = ("train", "train.mask", "val", "val.mask", "test", "test.mask")
    manifest = {"sha256": {name: sha for name, sha in zip(names, ONPOLICY_DATA_SHA)}}
    (work / "manifest.json").write_text(json.dumps(manifest))
    cli.check_onpolicy_corpus(run)
    manifest["sha256"]["train"] = "0" * 64
    (work / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(RuntimeError, match="digests"):
        cli.check_onpolicy_corpus(run)


def test_short_preview_is_multi_node_and_baseline_eval_is_single_gpu():
    native = preview(
        "scripts/adaptation/qwen_slot_onpolicy.py",
        "distinct_causal",
        "short",
        "--dry",
        env=dict(os.environ, SPS_EXPERIMENT_SUITE=SUITE),
    )
    named = preview(
        "scripts/run_train_jobs.py",
        "--experiment",
        "qwen-slot-onpolicy/distinct_causal",
        "--phase",
        "short",
        "--dry",
    )
    assert native == named
    payload = native["payload"]
    assert payload["instance_type"] == "a100.4gpu"
    assert (payload["n_workers"], payload["processes_per_worker"]) == (4, 4)
    assert payload["env_variables"]["SPS_MPI_NODES"] == "4"
    assert payload["env_variables"]["SPS_MPI_GPUS_PER_NODE"] == "4"
    assert "torch.distributed.run" not in payload["script"]
    assert native["output_dir"] == str(OnpolicyShort().output)
    command = shlex.split(shlex.split(payload["script"])[-1])
    assert command[-4:] == ["distinct_causal", "short", "--worker", "train"]

    full = preview(
        "scripts/adaptation/qwen_slot_onpolicy.py",
        "distinct_causal",
        "train",
        "--dry",
        env=dict(os.environ, SPS_EXPERIMENT_SUITE=SUITE),
    )
    assert full["payload"]["instance_type"] == "a100.4gpu"
    assert (full["payload"]["n_workers"], full["payload"]["processes_per_worker"]) == (4, 4)
    assert full["output_dir"] == str(OnpolicyTrain().output)
    command = shlex.split(shlex.split(full["payload"]["script"])[-1])
    assert command[-4:] == ["distinct_causal", "train", "--worker", "train"]

    baseline = preview(
        "scripts/adaptation/qwen_slot_onpolicy.py",
        "baseline-short",
        "eval",
        "--dry",
        env=dict(os.environ, SPS_EXPERIMENT_SUITE=SUITE),
    )
    body = baseline["payload"]
    assert body["instance_type"] == "a100.1gpu"
    assert (body["n_workers"], body["processes_per_worker"]) == (1, 1)
    assert baseline["output_dir"] == str(BaselineShortEval().output)
    command = shlex.split(shlex.split(body["script"])[-1])
    assert command[-4:] == ["baseline-short", "eval", "--worker", "eval"]


def test_stop_ids_reads_generation_config(tmp_path):
    (tmp_path / "generation_config.json").write_text(
        json.dumps({"eos_token_id": [151645, 151643]})
    )
    tokenizer = type("Tok", (), {"eos_token_id": 151645})()
    assert traces._stop_ids(tokenizer, tmp_path) == [151643, 151645]
    assert traces._stop_ids(tokenizer, tmp_path / "missing") == [151645]


def test_load_records_drops_a_torn_trailing_line(tmp_path):
    path = tmp_path / "records.jsonl"
    good = {"uuid": "u0", "rejected": None}
    path.write_text(json.dumps(good) + "\n" + '{"uuid": "u1", "rej')
    assert traces._load_records(path) == [good]
    assert traces._rejected_counts(path) == {}


def test_trace_shard_runs_on_the_pinned_runtime():
    inner = shlex.split(
        shlex.split(
            preview(
                "scripts/adaptation/qwen_slot_onpolicy.py",
                "shard-0",
                "trace",
                "--dry",
                env=dict(os.environ, SPS_EXPERIMENT_SUITE=SUITE),
            )["payload"]["script"]
        )[-1]
    )
    assert inner[0].endswith("/vllm-runtime/python")
    for name, phase in (("select", "select"), ("pack", "pack")):
        inner = shlex.split(
            shlex.split(
                preview(
                    "scripts/adaptation/qwen_slot_onpolicy.py",
                    name,
                    phase,
                    "--dry",
                    env=dict(os.environ, SPS_EXPERIMENT_SUITE=SUITE),
                )["payload"]["script"]
            )[-1]
        )
        assert inner[0].endswith("/.venv/bin/python")


def test_trace_shard_rejects_a_wrong_runtime_commit(tmp_path, monkeypatch):
    monkeypatch.setattr(TraceShard, "runtime", tmp_path)
    (tmp_path / "source-commit.txt").write_text("deadbeef")
    monkeypatch.setattr(sys, "argv", ["qwen_slot_onpolicy.py", "shard-0", "trace", "--dry"])
    with pytest.raises(RuntimeError, match="runtime revision"):
        runpy.run_path(str(REPO / "scripts/adaptation/qwen_slot_onpolicy.py"), run_name="__main__")


def test_generate_empty_shard_creates_empty_records_file(tmp_path, monkeypatch):
    import transformers

    monkeypatch.setattr(TraceShard, "root", tmp_path)
    tokenizer = Characters()
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: tokenizer)
    monkeypatch.setattr(traces, "_stop_ids", lambda tokenizer, snapshot: [151645])

    prompts = tmp_path / "traces" / "prompts"
    prompts.mkdir(parents=True)
    (prompts / "shard-0.jsonl").write_text("")
    work = tmp_path / "traces" / "shard-0"
    work.mkdir(parents=True)
    traces.generate(TraceShard(0), work)
    assert (work / "records.jsonl").read_text() == ""
    assert (work / "done.json").is_file()


class SimpleTokenizer:
    eos_token_id = 151645

    def apply_chat_template(
        self, messages, tokenize=False, add_generation_prompt=False, enable_thinking=False
    ):
        return "|".join(message["content"] for message in messages)

    def __call__(self, text, add_special_tokens=False, **kwargs):
        return {"input_ids": [ord(char) for char in text]}

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(value) for value in ids)


def test_generate_preserves_prompt_order(tmp_path, monkeypatch):
    import types
    import transformers

    monkeypatch.setattr(TraceShard, "root", tmp_path)
    tokenizer = SimpleTokenizer()
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: tokenizer)
    monkeypatch.setattr(traces, "_stop_ids", lambda tokenizer, snapshot: [151645])

    vllm = types.ModuleType("vllm")
    vllm.SamplingParams = lambda **kw: kw
    vllm.LLM = type(
        "LLM",
        (),
        {
            "__init__": lambda self, **kw: None,
            "generate": lambda self, prompts, params, use_tqdm=False: [
                type("Resp", (), {"outputs": [type("Out", (), {"token_ids": [65, 151645], "finish_reason": "stop"})()]})()
                for _ in prompts
            ],
        },
    )
    monkeypatch.setitem(sys.modules, "vllm", vllm)

    prompts = tmp_path / "traces" / "prompts"
    prompts.mkdir(parents=True)
    context = 32
    rows = [
        {"uuid": "u0", "domain": "chat", "order": 0, "messages": [turn("user", "Q")]},
        {"uuid": "u1", "domain": "chat", "order": 1, "messages": [turn("user", "L" * context)]},
        {"uuid": "u2", "domain": "chat", "order": 2, "messages": [turn("user", "Q2")]},
    ]
    (prompts / "shard-0.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    work = tmp_path / "traces" / "shard-0"
    work.mkdir(parents=True)
    traces.generate(replace(TraceShard(0), context=context), work)

    records = [json.loads(line) for line in (work / "records.jsonl").open()]
    assert [record["uuid"] for record in records] == ["u0", "u1", "u2"]
    assert records[1]["rejected"] == "no_generation_room"
    assert records[0]["rejected"] is None and records[2]["rejected"] is None
    assert records[0]["messages"][-1] == {"role": "assistant", "content": "A"}


def test_scores_record_keeps_own_flat_and_names_multiple_sets():
    from workloads.adaptation import qwen_slot_orthrus as worker

    own = dict(kl=1.0, agreement=0.5)
    assert worker.scores_record({"own": own}) == own
    both = {"onpolicy": own, "corpus": dict(kl=2.0, agreement=0.25)}
    assert worker.scores_record(both) == {"sets": both}


def test_identity_records_evaluation_sets_only_when_defined():
    from workloads.adaptation import qwen_slot_orthrus as worker

    short = worker.identity(OnpolicyShort())
    assert short["data"] == list(ONPOLICY_DATA_SHA)
    assert short["evaluation_sets"] == [
        ("onpolicy", str(OnpolicyShort().data)),
        ("corpus", str(OnpolicyShort().evaluation_sets[1][1])),
    ]
    baseline = BaselineShortEval()
    assert [name for name, _ in baseline.evaluation_sets] == ["onpolicy", "corpus"]
    plain = worker.identity(
        type("Run", (), dict(
            config="distinct_causal", horizons=32, anchors=256, steps=300, batch=128,
            lr=2e-4, warmup=0.05, seed=1337, context=2048,
            source="s", backend="flex_attention", data_sha=("a",),
        ))()
    )
    assert "evaluation_sets" not in plain
