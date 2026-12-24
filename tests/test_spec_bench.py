"""Trajectory benchmark contracts: tables, prompts, engines, summaries and launch gates."""

from dataclasses import replace
import json
import os
from pathlib import Path
import runpy
import shlex
import subprocess
import sys

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

import experiments.environment as environment
from experiments import qwen_slot_orthrus
from experiments import spec_bench as family
from orchestration.named.registry import family_runs
from workloads.evaluation import spec_bench as bench

REPO = Path(__file__).resolve().parents[1]
SUITE = "ar-sps-qwen3-1.7b-instruct"
SCRIPT = "scripts/evaluation/spec_bench.py"


def test_converters_normalize_each_dataset():
    gsm = bench.gsm8k_rows([{"question": "Q", "answer": "steps\n#### 1,250"}])
    assert gsm == [dict(id="0", question="Q", gold="1250", reference="steps\n#### 1,250")]
    math = bench.math_rows([{"unique_id": "u", "problem": "P", "answer": "\\frac{1}{2}", "solution": "S"}])
    assert (math[0]["id"], math[0]["gold"]) == ("u", "\\frac{1}{2}")
    code = bench.humaneval_rows(
        [dict(task_id="HumanEval/0", prompt="def f():\n", canonical_solution="    return 1", test="assert f() == 1", entry_point="f")]
    )
    assert (code[0]["id"], code[0]["entry_point"]) == ("HumanEval/0", "f")
    mbpp = bench.mbpp_rows([dict(task_id=1, text="T", code="pass", test_list=["assert True"], test_setup_code=[])])
    assert mbpp == [dict(id="1", question="T", canonical="pass", tests=["assert True"], setup=[])]


def fixtures(folder):
    """One small file per dataset, in the layout of the pinned revisions."""
    folder.mkdir()
    pq.write_table(pa.table({"question": ["a"], "answer": ["x\n#### 3"]}), folder / "gsm8k.parquet")
    (folder / "math.jsonl").write_text(json.dumps(dict(unique_id="m", problem="p", answer="1", solution="s")) + "\n")
    pq.write_table(
        pa.table({"task_id": ["h"], "prompt": ["def g():"], "canonical_solution": ["    pass"], "test": [""], "entry_point": ["g"]}),
        folder / "humaneval.parquet",
    )
    pq.write_table(
        pa.table({"task_id": [7], "text": ["t"], "code": ["pass"], "test_list": [["assert True"]], "test_setup_code": [[]]}),
        folder / "mbpp.parquet",
    )
    return {"openai/gsm8k": folder / "gsm8k.parquet", "HuggingFaceH4/MATH-500": folder / "math.jsonl", "openai/openai_humaneval": folder / "humaneval.parquet", "google-research-datasets/mbpp": folder / "mbpp.parquet"}


def test_prepare_pins_tables_and_load_rows_detects_changes(tmp_path, monkeypatch):
    import huggingface_hub

    files = fixtures(tmp_path / "raw")
    seen = []

    def download(repo, name, repo_type, revision):
        assert repo_type == "dataset"
        seen.append((repo, name, revision))
        return str(files[repo])

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    manifest = bench.prepare(family.SpecBenchData(), tmp_path / "data")
    assert seen == [(task.dataset, task.file, task.revision) for task in family.TASKS]
    assert manifest["gsm8k"]["rows"] == 1 and manifest["mbpp"]["executed"] is True
    assert manifest["math500"]["executed"] is False
    monkeypatch.setattr(family.SpecBenchEval, "root", tmp_path)
    run = family.SpecBenchEval("ar", "gsm8k")
    rows, entry = bench.load_rows(run, "gsm8k")
    assert rows[0]["gold"] == "3" and entry["sha256"] == manifest["gsm8k"]["sha256"]
    table = tmp_path / "data" / "gsm8k.jsonl"
    table.write_text(table.read_text() + table.read_text())
    with pytest.raises(ValueError):
        bench.load_rows(run, "gsm8k")


def test_prompt_is_a_nonthinking_chat_question():
    class Tokenizer:
        def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking, return_dict):
            assert tokenize and add_generation_prompt and not enable_thinking and not return_dict
            self.messages = messages
            return [1, 2, 3]

    task, tokenizer = family.TASKS[1], Tokenizer()
    ids = bench.prompt_ids(tokenizer, task, {"question": "What is 2+2?"})
    assert ids == [1, 2, 3]
    assert tokenizer.messages == [{"role": "user", "content": "What is 2+2?\n\n" + task.instruction}]


def test_engine_arguments_follow_the_drafting_method(tmp_path, monkeypatch):
    monkeypatch.setattr(family, "SLOT_ROOT", tmp_path)
    plain = bench.engine_arguments(family.SpecBenchEval("ar", "gsm8k"))
    assert "speculative_config" not in plain
    assert (plain["max_num_seqs"], plain["enforce_eager"], plain["attention_config"]) == (1, True, {"backend": "TRITON_ATTN"})
    head = tmp_path / "hub/models--AngelSlim--Qwen3-1.7B_eagle3/snapshots" / family.EAGLE_REVISION
    monkeypatch.setattr(family, "HF_HOME", tmp_path)
    eagle = bench.engine_arguments(family.SpecBenchEval("eagle3-8", "gsm8k"))["speculative_config"]
    # The runtime is offline: the head must be a local directory, not a hub id.
    assert eagle == dict(method="eagle3", model=str(head), num_speculative_tokens=8)
    export = tmp_path / "shared_causal" / "train" / "model"
    export.mkdir(parents=True)
    (export / "config.json").write_text(json.dumps(dict(sps_horizons=32)))
    anchored = bench.engine_arguments(family.SpecBenchEval("slot-anchored-shared_causal-8", "mbpp"))
    assert anchored["model"] == str(export)
    assert anchored["speculative_config"] == dict(method="custom_class", model=family.ANCHORED_PROPOSER, num_speculative_tokens=8)
    # The anchored arm serves the copy staged under its own class name.
    served = tmp_path / "served"
    assert bench.engine_arguments(family.SpecBenchEval("slot-anchored-shared_causal-8", "mbpp"), served=served)["model"] == str(served)
    long = family.Arm("slot-greedy", "anchored_slots", 32, "shared_causal")
    with pytest.raises(ValueError):
        bench.engine_arguments(replace(family.SpecBenchEval("slot-greedy", "mbpp"), arms=(long,)))
    with pytest.raises(ValueError):
        bench.engine_arguments(replace(family.SpecBenchEval("odd", "mbpp"), arms=(family.Arm("odd", "oracle", 1),)))


def test_the_fused_slot_loop_stays_retired():
    # No arm drafts through the fork's fused proposer; the slot arms are the
    # anchored ones under names of their own.
    assert {arm.method for arm in family.ARMS} == {None, "eagle3", "anchored_slots", "orthrus"}
    names = {run.arm for run in family.SpecBenchEval.experiment_configs() if isinstance(run, family.SpecBenchEval)}
    assert not [name for name in names if name.startswith("slot-") and not name.startswith("slot-anchored-")]
    # Nothing a job can launch names that proposer, outside the older families
    # that run in their own runtime.
    older = {"src/workloads/serving/vllm_sps_evaluate.py", "src/workloads/serving/serving_runtime.py"}
    offenders = [
        str(path.relative_to(REPO))
        for folder in ("src", "scripts")
        for path in sorted((REPO / folder).rglob("*.py"))
        if "sps_proposer" in path.read_text() and str(path.relative_to(REPO)) not in older
    ]
    assert offenders == []


def test_anchored_export_renames_only_the_architecture(tmp_path):
    export = tmp_path / "train" / "model"
    export.mkdir(parents=True)
    weights = tmp_path / "weights.safetensors"
    weights.write_bytes(b"weights")
    for name in ("slot.safetensors", "tokenizer.json"):
        (export / name).symlink_to(weights)
    config = dict(architectures=["SlotQwen3ForCausalLM"], sps_horizons=32, slot_mask="causal")
    (export / "config.json").write_text(json.dumps(config))
    model = bench.anchored_export(export, tmp_path / "work")
    served = json.loads((model / "config.json").read_text())
    assert served == dict(config, architectures=[family.ANCHORED_ARCHITECTURE], sps_export=str(export))
    assert sorted(path.name for path in model.iterdir()) == ["config.json", "slot.safetensors", "tokenizer.json"]
    # Weights link through to what the export's own links resolve to.
    assert all((model / name).read_bytes() == b"weights" for name in ("slot.safetensors", "tokenizer.json"))
    # A retry finds the copy in place.
    assert bench.anchored_export(export, tmp_path / "work") == model
    assert json.loads((export / "config.json").read_text()) == config
    # Another export never inherits the links of the first.
    other = tmp_path / "other" / "model"
    other.mkdir(parents=True)
    (other / "slot.safetensors").write_bytes(b"other weights")
    (other / "config.json").write_text(json.dumps(dict(config, slot_mask="bidirectional")))
    rebuilt = bench.anchored_export(other, tmp_path / "work")
    assert rebuilt == model and (rebuilt / "slot.safetensors").read_bytes() == b"other weights"
    assert sorted(path.name for path in model.iterdir()) == ["config.json", "slot.safetensors"]
    assert json.loads((model / "config.json").read_text())["slot_mask"] == "bidirectional"


def orthrus_checkpoint(tmp_path, monkeypatch, *, frozen=True, complete=True):
    """A backbone snapshot and a one-layer Orthrus checkpoint, with tiny tensors."""
    import huggingface_hub
    from safetensors.torch import save_file

    home = tmp_path / "hub"
    monkeypatch.setattr(family, "HF_HOME", home)
    monkeypatch.setattr(family.SpecBenchEval, "root", tmp_path)
    monkeypatch.setattr(family.SpecBenchWeights, "root", tmp_path)
    fields = {key: 1 for key in bench.ARCHITECTURE_FIELDS}
    backbone = home / "hub/models--Qwen--Qwen3-1.7B/snapshots" / family.REVISION
    backbone.mkdir(parents=True)
    (backbone / "config.json").write_text(json.dumps(dict(fields, rope_theta=1000000, rope_scaling=None)))
    # The snapshot stores its tied head beside the embeddings; the block checkpoint does not.
    base = {"embed_tokens": torch.ones(2, 2), "lm_head.weight": torch.ones(2, 2), "layers.0.q_proj": torch.ones(2, 2), "layers.0.q_norm": torch.ones(2)}
    save_file(base, backbone / "model.safetensors")
    (backbone / "model.safetensors.index.json").write_text(json.dumps(dict(weight_map={name: "model.safetensors" for name in base})))
    for name in family.TOKENIZER_FILES:
        (backbone / name).write_text("{}")
    block = {name: value.clone() for name, value in base.items() if name != "lm_head.weight"}
    for part in ("q_proj_diff", "k_proj_diff", "v_proj_diff", "o_proj_diff", "q_norm_diff", "k_norm_diff"):
        block[f"layers.0.self_attn.{part}.weight"] = torch.full((2, 2), 2.0)
    if not frozen:
        block["layers.0.q_proj"] = torch.zeros(2, 2)
    if not complete:
        del block["embed_tokens"]
    config = dict(
        fields,
        rope_parameters=dict(rope_theta=1000000, rope_type="default"),
        architectures=["OrthrusLM"],
        auto_map={"AutoModelForCausalLM": "modeling_orthrus.OrthrusLM"},
        block_size=32,
        mask_token_id=151669,
    )
    checkpoint = home / "hub/models--chiennv--Orthrus-Qwen3-1.7B/snapshots" / family.ORTHRUS_REVISION
    checkpoint.mkdir(parents=True)
    save_file(block, checkpoint / "model.safetensors")
    (checkpoint / "config.json").write_text(json.dumps(config))
    seen = []

    def download(repo, name, revision):
        seen.append((repo, name, revision))
        return checkpoint / name

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    return family.SpecBenchWeights(), seen


def test_orthrus_weights_are_renamed_audited_and_served(tmp_path, monkeypatch):
    run, seen = orthrus_checkpoint(tmp_path, monkeypatch)
    parts = ("q_proj_diff", "k_proj", "o_proj_diff", "q_norm_diff", "v_proj_diff", "k_norm_diff", "q_proj")
    assert [bench.loadable_name(f"layers.0.self_attn.{part}.weight") for part in parts] == [
        f"layers.0.self_attn.{part}.weight"
        for part in ("draft_q", "k_proj", "draft_o", "draft_q_norm", "draft_v", "draft_k_norm", "q_proj")
    ]
    record = bench.orthrus_export(run, tmp_path / "work")
    assert seen == [(family.ORTHRUS, name, family.ORTHRUS_REVISION) for name in (run.file, "config.json")]
    assert (record["tensors"], record["block_size"], record["mask_token_id"]) == (dict(frozen=3, diffusion=6), 32, 151669)
    assert record["sha256"] == bench.digest(tmp_path / "work/model/model.safetensors")
    source = json.loads((tmp_path / "hub/hub/models--chiennv--Orthrus-Qwen3-1.7B/snapshots" / family.ORTHRUS_REVISION / "config.json").read_text())
    served = json.loads((tmp_path / "work/model/config.json").read_text())
    # Only the class name changes: the hub code is never imported.
    assert served == {key: value for key, value in source.items() if key != "auto_map"} | dict(architectures=[family.ORTHRUS_ARCHITECTURE])
    model = tmp_path / "work/model"
    assert sorted(path.name for path in model.iterdir()) == sorted(("config.json", "model.safetensors", *family.TOKENIZER_FILES))
    # One linked weight file and the backbone's own tokenizer.
    assert all(path.is_symlink() for path in model.iterdir() if path.name != "config.json")
    assert json.loads((tmp_path / "work/weights.json").read_text()) == record
    # The publication wrapper renames the worker's directory into place.
    (tmp_path / "work").rename(run.output)
    orthrus = bench.engine_arguments(family.SpecBenchEval("orthrus-8", "gsm8k"))
    assert orthrus["model"] == str(run.output / "model")
    assert orthrus["speculative_config"] == dict(method="custom_class", model=family.ORTHRUS_PROPOSER, num_speculative_tokens=8)
    with pytest.raises(ValueError):
        bench.engine_arguments(replace(family.SpecBenchEval("orthrus-8", "gsm8k"), arms=(family.Arm("orthrus-8", "orthrus", 32),)))


@pytest.mark.parametrize("damage", ["frozen", "complete"])
def test_orthrus_export_refuses_a_foreign_backbone(tmp_path, monkeypatch, damage):
    run, _ = orthrus_checkpoint(tmp_path, monkeypatch, **{damage: False})
    with pytest.raises(ValueError):
        bench.orthrus_export(run, tmp_path / "work")
    assert not (tmp_path / "work/weights.json").exists()


def test_summarize_counts_rounds_and_conditional_acceptance():
    def spec(histogram):
        steps = sum(histogram)
        return dict(
            num_spec_steps=steps,
            num_accepted_draft_tokens=sum(index * count for index, count in enumerate(histogram)),
            num_draft_tokens=4 * steps,
            acceptance_histogram=histogram,
        )

    timed = [dict(token_ids=[1] * 10, seconds=1.0, spec=None), dict(token_ids=[1] * 6, seconds=1.0, spec=None)]
    plain = bench.summarize(timed)
    assert (plain["timed_rows"], plain["tokens"], plain["tokens_per_second"]) == (2, 16, 8.0)
    assert "rounds" not in plain
    # Eight rounds with four drafts each: two accept all four, two accept three,
    # two accept two and two accept none; each round emits its drafts and a bonus.
    histogram = [2, 0, 2, 2, 2]
    timed = [dict(token_ids=[1] * 26, seconds=1.0, spec=spec(histogram))]
    summary = bench.summarize(timed)
    assert (summary["rounds"], summary["accepted_drafts"], summary["accepted_per_round"]) == (8, 18, 2.25)
    assert (summary["tokens_per_round"], summary["draft_acceptance_rate"]) == (3.25, 18 / 32)
    # Position 0 is offered in eight rounds, position 1 in six, position 2 in six, position 3 in four.
    assert summary["conditional_acceptance"] == [0.75, 1.0, 0.667, 0.5]
    assert bench.counter_deltas({"a": 1, "p": [1, 2]}, {"a": 4, "p": [3, 2], "new": 9}) == {"a": 3, "p": [2, 0]}


def test_answers_and_code_are_extracted_but_never_run():
    assert bench.boxed("so $\\boxed{\\frac{1}{2}}$ done") == "\\frac{1}{2}"
    assert bench.boxed("no box") is None and bench.boxed("\\boxed{\\sqrt{2}") is None
    assert bench.normalize_math("\\left(\\dfrac{ 1 }{2}\\right) cm") == "(\\frac{1}{2})cm"
    assert bench.code_block("Here:\n```python\ndef f():\n    return 1\n```\n") == "def f():\n    return 1\n"
    assert bench.code_block("no block") == "no block"


def test_score_needs_no_sandbox():
    gsm = family.TASKS[0]
    rows = [dict(id="a", gold="42"), dict(id="b", gold="7")]
    trajectories = [dict(id="a", text="x\n#### 42", finish_reason="stop"), dict(id="b", text="x\n#### nope", finish_reason="length")]
    assert bench.score(gsm, rows, trajectories) == dict(correct=1, accuracy=0.5, invalid_rate=0.5, capped_rate=0.5)
    math = family.TASKS[1]
    rows = [dict(id="a", gold="\\frac{1}{2}"), dict(id="b", gold="9")]
    trajectories = [dict(id="a", text="\\boxed{\\dfrac{1}{2}}", finish_reason="stop"), dict(id="b", text="\\boxed{\\left(2\\right)}", finish_reason="stop")]
    assert bench.score(math, rows, trajectories)["accuracy"] == 0.5
    code = family.TASKS[2]
    scored = bench.score(code, [dict(id="a")], [dict(id="a", text="```python\npass\n```", finish_reason="stop")])
    assert scored == dict(capped_rate=0.0)


def test_family_lists_data_and_every_arm_per_task():
    runs = family_runs("qwen3-instruct-spec-bench")
    expected = [("data", "prepare"), ("orthrus-weights", "prepare")]
    for arm in family.ARMS:
        for task in family.TASKS:
            shards = dict(arm.shards).get(task.name, 1)
            if shards == 1:
                expected.append((f"{arm.name}-{task.name}", "eval"))
            else:
                expected.extend(
                    (f"{arm.name}-{task.name}-shard{index}of{shards}", "eval")
                    for index in range(shards)
                )
                expected.append((f"{arm.name}-{task.name}", "merge"))
    assert sorted(runs) == sorted(expected)
    assert [task.name for task in family.TASKS if task.executed] == ["humaneval", "mbpp"]
    assert all((REPO / run.script).is_file() for run in runs.values())
    assert family.SpecBenchEval("eagle3-8", "math500").name == "eagle3-8-math500"
    # Every trained configuration is served from its own export by the anchored
    # loop, which cuts a causal group at its last read slot; a bidirectional
    # group always needs every trained slot.
    anchored = {}
    for arm in family.ARMS:
        if arm.method == "anchored_slots":
            anchored.setdefault((arm.export_root, arm.export, arm.export_phase), []).append(arm.drafts)
    assert anchored == {
        ("orthrus", config, "train"): ([8, 31] if mask == "causal" else [31])
        for config, (_, mask, _) in qwen_slot_orthrus.CONFIGURATIONS.items()
    } | {
        ("onpolicy", "distinct_causal", "train"): [31],
        ("onpolicy", "distinct_causal", "short"): [31],
    }
    onpolicy = family.SpecBenchEval("slot-anchored-onpolicy-31", "gsm8k")
    assert onpolicy.definition.export_root == "onpolicy"
    assert (onpolicy.shards, onpolicy.shard, onpolicy.name) == (
        4,
        0,
        "slot-anchored-onpolicy-31-gsm8k-shard0of4",
    )
    assert onpolicy.output.name == "gsm8k-shard-0-of-4"
    assert (
        family.SpecBenchEval("slot-anchored-onpolicy-31", "gsm8k", shard=3).name
        == "slot-anchored-onpolicy-31-gsm8k-shard3of4"
    )
    assert family.SpecBenchEval("slot-anchored-onpolicy-31", "humaneval").name == (
        "slot-anchored-onpolicy-31-humaneval"
    )
    merge = family.SpecBenchMerge("slot-anchored-onpolicy-31", "gsm8k")
    assert merge.name == "slot-anchored-onpolicy-31-gsm8k" and merge.shards == 4
    assert merge.output == merge.root / "slot-anchored-onpolicy-31" / "gsm8k"
    short = family.SpecBenchEval("slot-anchored-onpolicy-short-31", "math500", shard=1)
    assert short.shards == 4 and short.output.name == "math500-shard-1-of-4"
    short_arm = family.SpecBenchEval("slot-anchored-onpolicy-short-31", "math500").definition
    assert bench.slot_export_path(short_arm) == (
        family.ONPOLICY_ROOT / "distinct_causal" / "short" / "model"
    )


def preview(*args, env=None):
    out = subprocess.check_output([sys.executable, *args], text=True, env=env, cwd=REPO, stderr=subprocess.DEVNULL)
    return json.loads(out[out.index("{") :])


@pytest.mark.parametrize(
    "arm,task,phase",
    [
        ("data", "prepare", "prepare"),
        ("orthrus-weights", "prepare", "prepare"),
        ("ar", "gsm8k", "eval"),
        ("orthrus-31", "math500", "eval"),
        ("slot-anchored-distinct_causal-8", "gsm8k", "eval"),
    ],
)
def test_native_preview_matches_the_named_launcher(arm, task, phase):
    native = preview(SCRIPT, arm, task, "--dry", env=dict(os.environ, SPS_EXPERIMENT_SUITE=SUITE))
    name = arm if phase == "prepare" else f"{arm}-{task}"
    named = preview("scripts/run_train_jobs.py", "--experiment", f"qwen3-instruct-spec-bench/{name}", "--phase", phase, "--dry")
    assert native == named
    payload = native["payload"]
    assert payload["instance_type"] == "a100.1gpu"
    assert payload["env_variables"]["HF_HUB_DISABLE_XET"] == "1"
    command = shlex.split(shlex.split(payload["script"])[-1])
    assert command[command.index(SCRIPT) + 1 :] == [arm, task, "--worker"]
    runtime = family.SpecBenchEval.runtime / "python"
    if phase == "eval":
        assert command[0] == str(runtime)
    else:
        assert command[0] == str(environment.PYTHON)


def test_arms_wait_for_their_inputs_and_weights(tmp_path, monkeypatch):
    import contextlib

    from orchestration import mlspace_launch as jobs

    home, slots = tmp_path / "hf", tmp_path / "slots"
    monkeypatch.setattr(family, "HF_HOME", home)
    monkeypatch.setattr(family, "SLOT_ROOT", slots)
    monkeypatch.setattr(environment, "HF_HOME", home)
    monkeypatch.setattr(family.SpecBenchEval, "root", tmp_path)
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    (runtime / "source-commit.txt").write_text(bench.RUNTIME_COMMIT + "\n")
    monkeypatch.setattr(family.SpecBenchEval, "runtime", runtime)

    class Submitted(Exception):
        pass

    monkeypatch.setattr(jobs, "submission_lock", contextlib.nullcontext)
    monkeypatch.setattr(jobs.SubmissionBatch, "submit", lambda *args, **kwargs: (_ for _ in ()).throw(Submitted))

    def launch(arm, task):
        monkeypatch.setattr(sys, "argv", ["spec_bench.py", arm, task])
        with pytest.raises((RuntimeError, Submitted)) as caught:
            runpy.run_path(str(REPO / SCRIPT), run_name="__main__")
        return caught.value

    def touch(path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}")

    (tmp_path / "data").mkdir()
    backbone = home / "hub/models--Qwen--Qwen3-1.7B/snapshots" / family.REVISION / "config.json"
    eagle = home / "hub/models--AngelSlim--Qwen3-1.7B_eagle3/snapshots" / family.EAGLE_REVISION / "config.json"
    assert "manifest.json" in str(launch("ar", "gsm8k"))
    touch(tmp_path / "data" / "manifest.json")
    assert "config.json" in str(launch("ar", "gsm8k"))
    touch(backbone)
    assert "config.json" in str(launch("eagle3-8", "gsm8k"))
    touch(eagle)
    assert isinstance(launch("eagle3-8", "gsm8k"), Submitted)
    assert "trained.json" in str(launch("slot-anchored-distinct_causal-8", "mbpp"))
    touch(slots / "distinct_causal" / "train" / "trained.json")
    assert "config.json" in str(launch("slot-anchored-distinct_causal-8", "mbpp"))
    touch(slots / "distinct_causal" / "train" / "model" / "config.json")
    assert isinstance(launch("slot-anchored-distinct_causal-8", "mbpp"), Submitted)
    assert "weights.json" in str(launch("orthrus-8", "gsm8k"))
    touch(tmp_path / "orthrus-weights" / "weights.json")
    assert "config.json" in str(launch("orthrus-8", "gsm8k"))
    touch(tmp_path / "orthrus-weights" / "model" / "config.json")
    assert isinstance(launch("orthrus-8", "gsm8k"), Submitted)


def test_stored_trajectories_cut_a_torn_last_line(tmp_path):
    path = tmp_path / "trajectories.jsonl"
    assert bench.stored_trajectories(path) == []
    path.write_text('{"id": "a"}\n{"id": "b"}\n{"id":')
    assert [item["id"] for item in bench.stored_trajectories(path)] == ["a", "b"]
    assert path.read_text() == '{"id": "a"}\n{"id": "b"}\n'
    path.write_text('{"id": "a"}\n{"id":\n{"id": "b"}\n')
    with pytest.raises(ValueError):
        bench.stored_trajectories(path)


def finished_table(tmp_path, monkeypatch):
    """A two-row table whose trajectories are stored while its summary is missing."""
    import transformers

    monkeypatch.setattr(family.SpecBenchEval, "root", tmp_path)
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    (runtime / "source-commit.txt").write_text(bench.RUNTIME_COMMIT + "\n")
    monkeypatch.setattr(family.SpecBenchEval, "runtime", runtime)

    class Tokenizer:
        def apply_chat_template(self, *args, **kwargs):
            return [1, 2, 3]

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *args, **kwargs: Tokenizer())
    monkeypatch.setattr(bench, "build_engine", lambda run: pytest.fail("A finished table needs no engine"))
    table = tmp_path / "data" / "gsm8k.jsonl"
    table.parent.mkdir()
    rows = [dict(id="a", question="q", gold="1"), dict(id="b", question="q", gold="2")]
    table.write_text("".join(json.dumps(row) + "\n" for row in rows))
    (tmp_path / "data" / "manifest.json").write_text(json.dumps(dict(gsm8k=dict(rows=2, sha256=bench.digest(table)))))
    run = replace(family.SpecBenchEval("eagle3-8", "gsm8k"), tasks=(family.TASKS[0],))
    work = tmp_path / "eagle3-8" / "gsm8k"
    work.mkdir(parents=True)
    _, entry = bench.load_rows(run, "gsm8k")
    bench.write_json(work / "manifest.json", bench.identity(run, entry["sha256"]))
    spec = dict(num_spec_steps=2, num_accepted_draft_tokens=3, num_draft_tokens=8, acceptance_histogram=[0, 0, 2])
    stored = [
        dict(id="a", session=0, timed=False, token_ids=[1] * 5, seconds=9.0, text="#### 1", finish_reason="stop"),
        dict(id="b", session=0, timed=True, token_ids=[1] * 6, seconds=1.0, spec=spec, text="#### nope", finish_reason="stop"),
    ]
    # A crash tore the last line while the summary was still unwritten.
    (work / "trajectories.jsonl").write_text("".join(json.dumps(item) + "\n" for item in stored) + '{"id": "b", "ses')
    return run, work


def test_a_retry_of_a_finished_table_reports_what_was_stored(tmp_path, monkeypatch):
    run, work = finished_table(tmp_path, monkeypatch)
    summary = bench.evaluate(run, work)
    assert (summary["rows"], summary["generated_this_session"], summary["timed_rows"]) == (2, 0, 1)
    assert (summary["tokens_per_second"], summary["rounds"], summary["accepted_drafts"]) == (6.0, 2, 3)
    assert (summary["draft_acceptance_rate"], summary["conditional_acceptance"]) == (0.375, [1.0, 1.0])
    assert (summary["accuracy"], summary["invalid_rate"]) == (0.5, 0.5)
    assert summary["worker"] == bench.digest(Path(bench.__file__))
    assert bench.evaluate(run, work) == summary
    # Trajectories of another worker revision are never resumed.
    genuine = bench.digest
    monkeypatch.setattr(bench, "digest", lambda path: "revised" if Path(path).name == "spec_bench.py" else genuine(path))
    (work / "summary.json").unlink()
    with pytest.raises(ValueError):
        bench.evaluate(run, work)


def test_shard_rows_cover_the_table_once():
    rows = list(range(1319))
    parts = [bench.shard_rows(rows, index, 4) for index in range(4)]
    assert [len(part) for part in parts] == [329, 330, 330, 330]
    assert sum(parts, []) == rows
    with pytest.raises(ValueError):
        bench.shard_rows(rows, 4, 4)
    assert bench.shard_rows(rows, 0, 1) == rows


def test_merge_shards_combines_rows_and_recomputes_summary(tmp_path, monkeypatch):
    monkeypatch.setattr(family.SpecBenchMerge, "root", tmp_path)
    task = family.TASKS[0]
    arm = family.Arm(
        "merged-arm", "anchored_slots", 8, "distinct_causal", "orthrus", (("gsm8k", 2),)
    )
    run = replace(family.SpecBenchMerge("merged-arm", "gsm8k"), tasks=(task,), arms=(arm,))
    rows = [dict(id="a", question="q", gold="1"), dict(id="b", question="q", gold="2")]
    data = tmp_path / "data"
    data.mkdir()
    table = data / "gsm8k.jsonl"
    table.write_text("".join(json.dumps(row) + "\n" for row in rows))
    (data / "manifest.json").write_text(
        json.dumps(dict(gsm8k=dict(rows=2, sha256=bench.digest(table))))
    )
    expected = bench.identity(run, bench.load_rows(run, "gsm8k")[1]["sha256"])
    spec = dict(
        num_spec_steps=2,
        num_accepted_draft_tokens=3,
        num_draft_tokens=8,
        acceptance_histogram=[0, 0, 2],
    )
    for index, item in enumerate(
        [
            dict(id="a", session=0, timed=True, token_ids=[1] * 5, seconds=2.0,
                 spec=spec, text="#### 1", finish_reason="stop"),
            dict(id="b", session=0, timed=True, token_ids=[1] * 7, seconds=1.0,
                 spec=spec, text="#### nope", finish_reason="stop"),
        ]
    ):
        folder = tmp_path / "merged-arm" / f"gsm8k-shard-{index}-of-2"
        folder.mkdir(parents=True)
        bench.write_json(folder / "manifest.json", dict(expected, shard=[index, 2]))
        (folder / "trajectories.jsonl").write_text(json.dumps(item) + "\n")
        shard_summary = dict(
            expected,
            generated_this_session=1,
            spec_counters={"vllm:spec_decode_num_drafts": 2},
        )
        (folder / "summary.json").write_text(json.dumps(shard_summary))
    work = tmp_path / "merged-arm" / "gsm8k"
    work.mkdir()
    summary = bench.merge_shards(run, work)
    assert summary["rows"] == 2 and summary["generated_this_session"] == 2
    assert summary["tokens"] == 12 and summary["seconds"] == 3.0
    assert summary["tokens_per_second"] == 4.0
    assert summary["spec_counters"] == {"vllm:spec_decode_num_drafts": 4}
    assert summary["accuracy"] == 0.5
    stored = bench.stored_trajectories(work / "trajectories.jsonl")
    assert [item["id"] for item in stored] == ["a", "b"]


def test_sharded_preview_and_merge_launch_wiring():
    shard = preview(
        SCRIPT,
        "slot-anchored-onpolicy-31",
        "gsm8k",
        "--shard",
        "2",
        "--dry",
        env=dict(os.environ, SPS_EXPERIMENT_SUITE=SUITE),
    )
    named = preview(
        "scripts/run_train_jobs.py",
        "--experiment",
        "qwen3-instruct-spec-bench/slot-anchored-onpolicy-31-gsm8k-shard2of4",
        "--phase",
        "eval",
        "--dry",
    )
    assert shard == named
    command = shlex.split(shlex.split(shard["payload"]["script"])[-1])
    assert command[command.index(SCRIPT) + 1 :] == [
        "slot-anchored-onpolicy-31", "gsm8k", "--shard", "2", "--worker",
    ]
    assert shard["output_dir"].endswith("slot-anchored-onpolicy-31/gsm8k-shard-2-of-4")
    merge = preview(
        SCRIPT,
        "slot-anchored-onpolicy-31",
        "gsm8k",
        "--merge",
        "--dry",
        env=dict(os.environ, SPS_EXPERIMENT_SUITE=SUITE),
    )
    named_merge = preview(
        "scripts/run_train_jobs.py",
        "--experiment",
        "qwen3-instruct-spec-bench/slot-anchored-onpolicy-31-gsm8k",
        "--phase",
        "merge",
        "--dry",
    )
    assert merge == named_merge
    command = shlex.split(shlex.split(merge["payload"]["script"])[-1])
    assert command[command.index(SCRIPT) + 1 :] == [
        "slot-anchored-onpolicy-31", "gsm8k", "--merge", "--worker",
    ]
    assert merge["output_dir"].endswith("slot-anchored-onpolicy-31/gsm8k")
