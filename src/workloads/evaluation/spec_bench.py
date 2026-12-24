"""Trajectories and decode metrics for speculative decoding on four generation tasks."""

from dataclasses import asdict
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time

from experiments import spec_bench as family
from experiments.paper_benchmarks import PaperBenchmarks
from workloads.evaluation.gsm8k_answers import answer as gsm8k_answer
from workloads.evaluation.paper_benchmarks import digest, write_json

# The pinned runtime's wrapper keeps only the fork's packages on the path.
REPO_SRC = Path(__file__).resolve().parents[2]
RUNTIME_COMMIT = PaperBenchmarks.experiment_configs()[0].runtime_commit
# The slot export is served under the anchored class from a copy of its own.
ANCHORED_ARCHITECTURE = "AnchoredSlotQwen3ForCausalLM"


def gsm8k_rows(records):
    return [
        dict(
            id=str(index),
            question=record["question"],
            gold=gsm8k_answer(record["answer"]),
            reference=record["answer"],
        )
        for index, record in enumerate(records)
    ]


def math_rows(records):
    return [
        dict(
            id=record["unique_id"],
            question=record["problem"],
            gold=record["answer"],
            solution=record["solution"],
        )
        for record in records
    ]


def humaneval_rows(records):
    return [
        dict(
            id=record["task_id"],
            question=record["prompt"],
            canonical=record["canonical_solution"],
            test=record["test"],
            entry_point=record["entry_point"],
        )
        for record in records
    ]


def mbpp_rows(records):
    return [
        dict(
            id=str(record["task_id"]),
            question=record["text"],
            canonical=record["code"],
            tests=list(record["test_list"]),
            setup=list(record["test_setup_code"]),
        )
        for record in records
    ]


CONVERTERS = {
    "gsm8k": gsm8k_rows,
    "math500": math_rows,
    "humaneval": humaneval_rows,
    "mbpp": mbpp_rows,
}


def records(task, path):
    if task.file.endswith(".parquet"):
        import pyarrow.parquet as pq

        return pq.read_table(path).to_pylist()
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def prepare(run, work):
    """Pin the four datasets and write one normalized table per task."""
    from huggingface_hub import hf_hub_download

    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for task in run.tasks:
        path = hf_hub_download(task.dataset, task.file, repo_type="dataset", revision=task.revision)
        rows = CONVERTERS[task.name](records(task, path))
        if not rows or (not task.executed and any(row["gold"] is None for row in rows)):
            raise ValueError(f"Unusable {task.name} records")
        target = work / f"{task.name}.jsonl"
        with target.open("w") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        manifest[task.name] = dict(
            rows=len(rows),
            sha256=digest(target),
            dataset=task.dataset,
            revision=task.revision,
            file=task.file,
            executed=task.executed,
        )
    write_json(work / "manifest.json", manifest)
    return manifest


def load_rows(run, name):
    manifest = json.loads((run.data / "manifest.json").read_text())
    path = run.data / f"{name}.jsonl"
    if digest(path) != manifest[name]["sha256"]:
        raise ValueError(f"Changed {name} benchmark table")
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if len(rows) != manifest[name]["rows"]:
        raise ValueError(f"Truncated {name} benchmark table")
    return rows, manifest[name]


def prompt_ids(tokenizer, task, row):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": row["question"] + "\n\n" + task.instruction}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=False,
    )


def eagle_head():
    """The pinned EAGLE-3 head inside the mirror that jobs read."""
    name = "models--" + family.EAGLE.replace("/", "--")
    return family.HF_HOME / "hub" / name / "snapshots" / family.EAGLE_REVISION


# What the block checkpoint's frozen tensors are read through.
ARCHITECTURE_FIELDS = (
    "hidden_size",
    "intermediate_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "rms_norm_eps",
    "vocab_size",
    "tie_word_embeddings",
    "max_position_embeddings",
)


def loadable_name(name):
    """An Orthrus diffusion weight under a name the Qwen3 loader leaves alone.

    Anything named `q_proj`, `k_proj` or `v_proj` is stacked into the backbone's
    packed projection, so the block's own projections are renamed.
    """
    for old, new in (
        ("q_proj_diff", "draft_q"),
        ("k_proj_diff", "draft_k"),
        ("v_proj_diff", "draft_v"),
        ("o_proj_diff", "draft_o"),
        ("q_norm_diff", "draft_q_norm"),
        ("k_norm_diff", "draft_k_norm"),
    ):
        if old in name:
            return name.replace(old, new)
    return name


def audit_backbone(checkpoint, snapshot, tied):
    """Every frozen tensor of the block checkpoint is the backbone's own."""
    import torch
    from safetensors import safe_open

    index = json.loads((snapshot / "model.safetensors.index.json").read_text())["weight_map"]
    # A tied head needs no tensor of its own.
    required = set(index) - {"lm_head.weight"} if tied else set(index)
    shards, frozen = {}, set()
    with safe_open(checkpoint, "pt") as handle:
        names = list(handle.keys())
        for name in names:
            if loadable_name(name) != name:
                continue
            if name not in required:
                raise ValueError(f"{name} is not a backbone tensor")
            if index[name] not in shards:
                shards[index[name]] = safe_open(snapshot / index[name], "pt")
            tensor, reference = handle.get_tensor(name), shards[index[name]].get_tensor(name)
            if tensor.dtype != reference.dtype or not torch.equal(tensor, reference):
                raise ValueError(f"{name} is not the backbone's tensor")
            frozen.add(name)
    if frozen != required:
        raise ValueError("The block checkpoint lacks backbone tensors")
    return dict(frozen=len(frozen), diffusion=len(names) - len(frozen))


def orthrus_export(run, work):
    """Serve the trained Orthrus block on the backbone it was frozen with."""
    from huggingface_hub import hf_hub_download

    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    files = {
        name: Path(hf_hub_download(run.repository, name, revision=run.revision))
        for name in (run.file, "config.json")
    }
    config = json.loads(files["config.json"].read_text())
    backbone = json.loads((run.snapshot / "config.json").read_text())
    if any(config.get(key) != backbone.get(key) for key in ARCHITECTURE_FIELDS):
        raise ValueError("The block was not trained on this architecture")
    if config["rope_parameters"] != dict(rope_theta=backbone["rope_theta"], rope_type="default") or backbone["rope_scaling"]:
        raise ValueError("The block was not trained with this rotary embedding")
    tensors = audit_backbone(files[run.file], run.snapshot, config["tie_word_embeddings"])
    if tensors["diffusion"] != 6 * config["num_hidden_layers"]:
        raise ValueError("Unexpected diffusion tensors")
    model = work / "model"
    model.mkdir()
    # Only the class name changes: the hub code is never imported.
    served = dict(config, architectures=[family.ORTHRUS_ARCHITECTURE])
    del served["auto_map"]
    write_json(model / "config.json", served)
    # The weights stay in the hub mirror; the tokenizer is the backbone's own,
    # as the block checkpoint ships none.
    (model / run.file).symlink_to(files[run.file])
    for name in run.tokenizer:
        (model / name).symlink_to(run.snapshot / name)
    record = dict(
        repository=run.repository,
        revision=run.revision,
        sha256=digest(files[run.file]),
        tensors=tensors,
        block_size=config["block_size"],
        mask_token_id=config["mask_token_id"],
    )
    write_json(work / "weights.json", record)
    return record


def anchored_export(export, work):
    """Serve a slot export under the anchored class: only the architecture name changes."""
    export, work = Path(export), Path(work)
    work.mkdir(parents=True, exist_ok=True)
    model = work / "anchored-model"
    config = model / "config.json"
    # Links left by another export would silently load its weights.
    if config.exists() and json.loads(config.read_text()).get("sps_export") != str(export):
        shutil.rmtree(model)
    model.mkdir(exist_ok=True)
    for source in export.iterdir():
        if source.name != "config.json" and not (model / source.name).exists():
            (model / source.name).symlink_to(source.resolve())
    write_json(
        config,
        dict(
            json.loads((export / "config.json").read_text()),
            architectures=[ANCHORED_ARCHITECTURE],
            sps_export=str(export),
        ),
    )
    return model


def slot_export_path(arm):
    """The serving export of a slot arm from its training family root."""
    root = family.ONPOLICY_ROOT if arm.export_root == "onpolicy" else family.SLOT_ROOT
    return root / arm.export / getattr(arm, "export_phase", "train") / "model"


def slot_export(run):
    """The training family's serving export behind a slot arm."""
    export = slot_export_path(run.definition)
    horizons = json.loads((export / "config.json").read_text())["sps_horizons"]
    if run.definition.drafts >= horizons:
        raise ValueError("Requested draft length exceeds the trained horizons")
    return export


def engine_arguments(run, *, served=None):
    """Single-request settings shared by every arm, plus its drafting method."""
    arm = run.definition
    arguments = dict(
        model=str(run.snapshot),
        dtype="bfloat16",
        enforce_eager=True,
        max_model_len=run.context,
        max_num_batched_tokens=run.context,
        max_num_seqs=1,
        enable_chunked_prefill=False,
        enable_prefix_caching=False,
        async_scheduling=False,
        attention_config={"backend": "TRITON_ATTN"},
        kv_cache_memory_bytes=2 << 30,
        disable_log_stats=False,
    )
    if arm.method is None:
        return arguments
    if arm.drafts < 1:
        raise ValueError("A drafting arm needs at least one draft")
    if arm.method == "eagle3":
        # The runtime is offline, so the head is given as its mirrored directory.
        arguments["speculative_config"] = dict(
            method="eagle3",
            model=str(eagle_head()),
            num_speculative_tokens=arm.drafts,
        )
    elif arm.method == "anchored_slots":
        arguments.update(
            model=str(served or slot_export(run)),
            speculative_config=dict(
                method="custom_class", model=family.ANCHORED_PROPOSER, num_speculative_tokens=arm.drafts
            ),
        )
    elif arm.method == "orthrus":
        export = run.weights / "model"
        block = json.loads((export / "config.json").read_text())["block_size"]
        if arm.drafts >= block:
            raise ValueError("Requested draft length exceeds the trained block")
        arguments.update(
            model=str(export),
            speculative_config=dict(
                method="custom_class", model=family.ORTHRUS_PROPOSER, num_speculative_tokens=arm.drafts
            ),
        )
    else:
        raise ValueError(f"Unsupported drafting method {arm.method!r}")
    return arguments


def build_engine(run, served=None):
    from vllm import LLM, ModelRegistry

    serving = {
        "anchored_slots": ("qwen_slot_anchored", ANCHORED_ARCHITECTURE),
        "orthrus": ("orthrus", family.ORTHRUS_ARCHITECTURE),
    }
    if run.definition.method in serving:
        # The runtime wrapper strips PYTHONPATH to the fork's site-packages, and
        # the registry inspects the class in a subprocess of its own.
        os.environ["PYTHONPATH"] = os.pathsep.join([str(REPO_SRC), os.environ.get("PYTHONPATH", "")])
        module, architecture = serving[run.definition.method]
        ModelRegistry.register_model(architecture, f"workloads.serving.{module}:{architecture}")
    arguments = engine_arguments(run, served=served)
    if run.definition.method is not None:
        # Per-request acceptance counts come from the scheduler itself. The global
        # counters are logged once per engine step, which differs between mechanisms.
        arguments["per_request_spec_decode_metrics"] = "summary"
    return LLM(**arguments)


def generate(llm, row, ids, max_tokens):
    import torch
    from vllm import SamplingParams

    torch.cuda.synchronize()
    started = time.monotonic()
    (result,) = llm.generate(
        [{"prompt_token_ids": ids}],
        SamplingParams(temperature=0, max_tokens=max_tokens),
        use_tqdm=False,
    )
    torch.cuda.synchronize()
    output = result.outputs[0]
    metrics = getattr(output, "spec_decode_metrics", None)
    return dict(
        id=row["id"],
        prompt_tokens=len(ids),
        token_ids=list(output.token_ids),
        text=output.text,
        finish_reason=output.finish_reason,
        seconds=time.monotonic() - started,
        spec=None if metrics is None else metrics.to_dict(),
    )


def counters(llm):
    return {
        metric.name: getattr(metric, "value", getattr(metric, "values", None))
        for metric in llm.get_metrics()
        if "spec_decode" in metric.name
    }


def counter_deltas(before, after):
    """Counter growth over a window; per-position vectors subtract element-wise."""
    deltas = {}
    for name, value in after.items():
        previous = before.get(name)
        if previous is None:
            continue
        if isinstance(value, list):
            deltas[name] = [total - old for total, old in zip(value, previous, strict=True)]
        else:
            deltas[name] = value - previous
    return deltas


def summarize(timed):
    """Decode speed and drafting efficiency over one session's timed trajectories."""
    tokens = sum(len(record["token_ids"]) for record in timed)
    seconds = sum(record["seconds"] for record in timed)
    summary = dict(
        timed_rows=len(timed),
        tokens=tokens,
        seconds=seconds,
        tokens_per_second=tokens / seconds if seconds else None,
    )
    specs = [record["spec"] for record in timed if record.get("spec")]
    if not specs:
        return summary
    rounds = sum(spec["num_spec_steps"] for spec in specs)
    accepted = sum(spec["num_accepted_draft_tokens"] for spec in specs)
    width = len(specs[0]["acceptance_histogram"])
    histogram = [sum(spec["acceptance_histogram"][j] for spec in specs) for j in range(width)]
    # The histogram counts rounds by accepted drafts: position i is offered in
    # the rounds that accepted all of their first i drafts.
    offered, rates = rounds, []
    for count in histogram[:-1]:
        offered -= count
        rates.append(round(offered / (offered + count), 3) if offered + count else None)
    return dict(
        summary,
        rounds=rounds,
        tokens_per_round=tokens / rounds if rounds else None,
        draft_tokens=sum(spec["num_draft_tokens"] for spec in specs),
        accepted_drafts=accepted,
        accepted_per_round=accepted / rounds if rounds else None,
        draft_acceptance_rate=accepted / sum(spec["num_draft_tokens"] for spec in specs),
        conditional_acceptance=rates,
    )


def boxed(text):
    """Content of the last \\boxed{...}, with its braces balanced."""
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    depth, index = 0, start + len("\\boxed")
    while index < len(text):
        if text[index] == "{":
            depth += 1
        elif text[index] == "}":
            depth -= 1
            if depth == 0:
                return text[start + len("\\boxed{") : index]
        index += 1
    return None


def normalize_math(value):
    """Conservative string normalization; symbolic equivalence is a later step."""
    for old, new in ((r"\left", ""), (r"\right", ""), (r"\dfrac", r"\frac"), (r"\tfrac", r"\frac"), (r"\!", ""), (r"\,", "")):
        value = value.replace(old, new)
    return value.replace(" ", "").strip("$")


def code_block(text):
    match = re.search(r"```(?:python|py)?[ \t]*\n(.*?)```", text, flags=re.S | re.I)
    return match[1] if match else text.strip()


def predicted_answers(task, trajectories):
    if task.name == "gsm8k":
        return {item["id"]: gsm8k_answer(item["text"]) for item in trajectories}
    if task.name == "math500":
        found = (boxed(item["text"]) for item in trajectories)
        return {item["id"]: normalize_math(value) if value else None for item, value in zip(trajectories, found)}
    return {}


def score(task, rows, trajectories):
    """Scores that need no sandbox; code tasks only keep their extracted code."""
    predicted = predicted_answers(task, trajectories)
    if not predicted:
        return dict(capped_rate=_capped(trajectories))
    gold = {row["id"]: row["gold"] for row in rows}
    hits = sum(
        value is not None and value == (gold[key] if task.name == "gsm8k" else normalize_math(gold[key]))
        for key, value in predicted.items()
    )
    return dict(
        correct=hits,
        accuracy=hits / len(predicted),
        invalid_rate=sum(value is None for value in predicted.values()) / len(predicted),
        capped_rate=_capped(trajectories),
    )


def _capped(trajectories):
    return sum(item["finish_reason"] == "length" for item in trajectories) / len(trajectories) if trajectories else None


def identity(run, table):
    """What a stored trajectory must have been generated with."""
    return dict(
        arm=json.loads(json.dumps(asdict(run.definition))),
        task=json.loads(json.dumps(asdict(run.settings))),
        table=table,
        model=family.BACKBONE,
        revision=family.REVISION,
        runtime=RUNTIME_COMMIT,
        context=run.context,
        worker=digest(Path(__file__)),
    )


def shard_rows(rows, shard, shards):
    """Contiguous row slice owned by one shard of a task."""
    if shards == 1:
        return rows
    if not 0 <= shard < shards:
        raise ValueError("Shard index out of range")
    return rows[len(rows) * shard // shards : len(rows) * (shard + 1) // shards]


def stored_trajectories(path):
    """Trajectories of earlier sessions; a line torn by a crash is cut off."""
    if not path.exists():
        return []
    lines = [line for line in path.read_text().split("\n") if line.strip()]
    items = []
    for index, line in enumerate(lines):
        try:
            items.append(json.loads(line))
        except json.JSONDecodeError:
            # Every line is fsynced once written, so only the last one can be torn.
            if index != len(lines) - 1:
                raise ValueError(f"Corrupt trajectory {index} in {path}")
            os.truncate(path, len("".join(item + "\n" for item in lines[:-1]).encode()))
    return items


def evaluate(run, work):
    sys.path.insert(0, str(REPO_SRC))
    if (run.runtime / "source-commit.txt").read_text().strip() != RUNTIME_COMMIT:
        raise RuntimeError("Unexpected vLLM runtime")
    work = Path(work)
    task = run.settings
    rows, entry = load_rows(run, task.name)
    ident = identity(run, entry["sha256"])
    if run.shards > 1:
        ident["shard"] = [run.shard, run.shards]
    rows = shard_rows(rows, run.shard, run.shards)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(run.snapshot, local_files_only=True)
    prompts = [prompt_ids(tokenizer, task, row) for row in rows]
    if any(len(ids) + task.max_tokens > run.context for ids in prompts):
        raise ValueError("A prompt does not leave room for its generation")
    path = work / "trajectories.jsonl"
    trajectories = stored_trajectories(path)
    if path.exists():
        if json.loads((work / "manifest.json").read_text()) != ident:
            raise ValueError("Incompatible trajectory resume")
    else:
        write_json(work / "manifest.json", ident)
    done = {item["id"] for item in trajectories}
    if all(row["id"] in done for row in rows) and (work / "summary.json").is_file():
        return json.loads((work / "summary.json").read_text())
    # Every process writes its own numbered session; the first trajectory of a
    # session pays for kernel compilation and stays out of the speed summary.
    session = 1 + max((item["session"] for item in trajectories), default=-1)
    pending = [pair for pair in zip(rows, prompts, strict=True) if pair[0]["id"] not in done]
    deltas = {}
    if pending:
        served = None
        if run.definition.method == "anchored_slots":
            served = anchored_export(slot_export(run), work)
        llm = build_engine(run, served)
        generate(llm, rows[0], prompts[0][:8], 8)
        before = counters(llm)
        with path.open("a") as stream:
            for index, (row, ids) in enumerate(pending, start=1):
                record = dict(generate(llm, row, ids, task.max_tokens), session=session, timed=index > 1)
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
        deltas = counter_deltas(before, counters(llm))
        del llm
        trajectories = stored_trajectories(path)

    # Speed is summed over every timed trajectory stored so far: a retry that
    # finds its table complete still reports what was measured.
    summary = dict(
        ident,
        rows=len(trajectories),
        generated_this_session=len(pending),
        **summarize([item for item in trajectories if item["timed"]]),
        spec_counters=deltas,
    )
    summary.update(score(task, rows, trajectories))
    write_json(work / "summary.json", summary)
    if task.executed:
        # Code is extracted, never executed: scoring runs in a sandbox later.
        gold = {row["id"]: row for row in rows}
        with (work / "generations.jsonl").open("w") as stream:
            for item in trajectories:
                stream.write(
                    json.dumps(dict(item, code=code_block(item["text"]), **gold[item["id"]]), ensure_ascii=False)
                    + "\n"
                )
    return summary


def merge_shards(run, work):
    """Combine completed row shards into the full trajectory table and summary."""
    work = Path(work)
    task = run.settings
    rows, entry = load_rows(run, task.name)
    expected = identity(run, entry["sha256"])
    trajectories = []
    counters = {}
    generated = 0
    for index, directory in enumerate(run.shard_outputs):
        summary_path = directory / "summary.json"
        if not summary_path.is_file():
            raise ValueError(f"Missing shard summary {summary_path}")
        manifest = json.loads((directory / "manifest.json").read_text())
        if manifest != dict(expected, shard=[index, run.shards]):
            raise ValueError(f"Unexpected shard manifest in {directory}")
        trajectories.extend(stored_trajectories(directory / "trajectories.jsonl"))
        shard_summary = json.loads(summary_path.read_text())
        generated += shard_summary.get("generated_this_session", 0)
        for name, value in shard_summary.get("spec_counters", {}).items():
            if name in counters and isinstance(value, list) and isinstance(counters[name], list):
                counters[name] = [a + b for a, b in zip(counters[name], value, strict=True)]
            elif name in counters and isinstance(value, (int, float)) and isinstance(counters[name], (int, float)):
                counters[name] += value
            else:
                counters.setdefault(name, value)
    ids = [item["id"] for item in trajectories]
    if len(ids) != len(rows) or len(set(ids)) != len(rows) or set(ids) != {row["id"] for row in rows}:
        raise ValueError("Shards do not cover the task rows exactly once")
    order = {row["id"]: index for index, row in enumerate(rows)}
    trajectories.sort(key=lambda item: order[item["id"]])
    with (work / "trajectories.jsonl").open("w") as stream:
        for item in trajectories:
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")
    summary = dict(
        expected,
        rows=len(trajectories),
        generated_this_session=generated,
        **summarize([item for item in trajectories if item["timed"]]),
        spec_counters=counters,
    )
    summary.update(score(task, rows, trajectories))
    write_json(work / "summary.json", summary)
    write_json(work / "manifest.json", expected)
    if task.executed:
        gold = {row["id"]: row for row in rows}
        with (work / "generations.jsonl").open("w") as stream:
            for item in trajectories:
                stream.write(
                    json.dumps(dict(item, code=code_block(item["text"]), **gold[item["id"]]), ensure_ascii=False)
                    + "\n"
                )
    return summary
