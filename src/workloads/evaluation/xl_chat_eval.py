"""Export, greedy generation and loop scoring of the XL chat models."""
import json
from pathlib import Path
import time

import numpy as np

from data.chat_template import EOS_ID, IM_END_ID, IM_START_ID, PREDICT_TOKEN_ID, decode, encode_prompt, encoding
from experiments.xl_chat_eval import MODELS, PROMPT_SETS
from workloads.adaptation.sps_xl_onpolicy import export_backbone, register_vllm_models
from workloads.evaluation.loops import record_metrics, summarize
from workloads.evaluation.paper_benchmarks import write_json

# GPT-2 text, `<|endoftext|>`, `<|im_start|>` and `<|im_end|>`: never the predict token or padding.
ALLOWED_TOKENS = [token for token in range(IM_END_ID + 1) if token != PREDICT_TOKEN_ID]
STOP_IDS = [IM_END_ID, EOS_ID]
BATCH = 128


def export(run, work):
    return export_backbone(run, work)


def records(path):
    """JSON lines of a record file; a torn final line from a crashed append is dropped.

    Lines split on `\\n` only: JSON strings never hold a raw newline, but chat text can hold
    Unicode line separators that `str.splitlines()` would cut.
    """
    lines = [line for line in Path(path).read_text().split("\n") if line.strip()]
    rows = []
    for index, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if index != len(lines) - 1:
                raise
    return rows


def generate(run, work):
    """Greedy continuations of one prompt set under the chat template, resumable by index."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    if (run.runtime / "source-commit.txt").read_text().strip() != run.runtime_commit:
        raise RuntimeError("Unexpected vLLM runtime revision")
    prompts = records(run.prompts_file)
    out_file = work / "records.jsonl"
    existing = records(out_file) if out_file.is_file() else []
    done = {record["index"] for record in existing}
    todo = [prompt for prompt in prompts if prompt["index"] not in done]
    out_file.write_text("".join(json.dumps(record) + "\n" for record in existing))
    began = time.monotonic()
    if todo:
        register_vllm_models()
        from vllm import LLM, SamplingParams

        enc = encoding()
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
        params = SamplingParams(
            temperature=0,
            max_tokens=run.max_tokens,
            stop_token_ids=STOP_IDS,
            allowed_token_ids=ALLOWED_TOKENS,
            detokenize=False,
        )
        for start in range(0, len(todo), BATCH):
            batch = todo[start : start + BATCH]
            inputs = []
            for prompt in batch:
                ids = encode_prompt(prompt["messages"], enc)
                if len(ids) > run.context - run.max_tokens:
                    raise ValueError(f"Prompt {prompt['index']} leaves no room for the generation")
                inputs.append(dict(prompt_token_ids=ids, prompt_tokens=len(ids)))
            outputs = engine.generate(
                [{"prompt_token_ids": item["prompt_token_ids"]} for item in inputs], params, use_tqdm=False
            )
            lines = []
            for prompt, item, response in zip(batch, inputs, outputs, strict=True):
                out, = response.outputs
                ids = list(out.token_ids)
                # vLLM keeps the stop token at the end of `token_ids` and names it in `stop_reason`;
                # a stop without either is the model's own `<|endoftext|>` (not returned as a token).
                stop = None
                if out.finish_reason == "stop":
                    named = out.stop_reason if isinstance(out.stop_reason, int) else None
                    last = ids[-1] if ids and ids[-1] in STOP_IDS else None
                    stop = named if named in STOP_IDS else last if last in STOP_IDS else EOS_ID
                record = dict(
                    index=prompt["index"],
                    source=prompt["source"],
                    prompt_tokens=item["prompt_tokens"],
                    generated_ids=ids,
                    finish_reason=out.finish_reason,
                    stop_token=stop,
                )
                lines.append(json.dumps(record) + "\n")
            with out_file.open("a") as stream:
                stream.writelines(lines)
            print(json.dumps(dict(model=run.model, prompts=run.prompts, done=min(start + len(batch), len(todo)), total=len(todo), seconds=round(time.monotonic() - began, 1))), flush=True)
    finish = {}
    rows = records(out_file)
    for record in rows:
        key = f"{record['finish_reason']}:{record['stop_token']}"
        finish[key] = finish.get(key, 0) + 1
    write_json(work / "done.json", dict(model=run.model, prompts=run.prompts, records=len(rows), finish=finish, seconds=time.monotonic() - began, runtime_commit=run.runtime_commit))


def loops(run, work):
    """Loop rate, turn-end stop rate and repetition statistics of every generated prompt set."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    enc = encoding()
    rng = np.random.default_rng(run.seed)
    summary, samples = {}, []
    for model in MODELS:
        for prompts in PROMPT_SETS:
            folder = run.root / "generations" / model / prompts
            done = json.loads((folder / "done.json").read_text())
            rows = records(folder / "records.jsonl")
            if len(rows) != done["records"] or not rows:
                raise RuntimeError(f"Incomplete generation for {model}/{prompts}")
            metrics = []
            for record in rows:
                metric = record_metrics(record["generated_ids"], run.min_loop_tokens, run.copies)
                metric["finish_reason"] = record["finish_reason"]
                metric["stop_token"] = record["stop_token"]
                metrics.append(metric)
            result = summarize(metrics)
            count = len(metrics)
            result["turn_end_stop_rate"] = sum(m["stop_token"] == IM_END_ID for m in metrics) / count
            result["eos_stop_rate"] = sum(m["stop_token"] == EOS_ID for m in metrics) / count
            result["cap_rate"] = sum(m["finish_reason"] == "length" for m in metrics) / count
            if prompts == "smoltalk" and model.startswith("sft-"):
                result["success"] = bool(
                    result["loop_rate"] <= run.loop_rate_target and result["turn_end_stop_rate"] >= run.stop_rate_target
                )
            summary[f"{model}/{prompts}"] = result
            for index in rng.choice(count, size=min(run.samples, count), replace=False):
                record = rows[int(index)]
                samples.append(dict(model=model, prompts=prompts, index=record["index"], finish_reason=record["finish_reason"], stop_token=record["stop_token"], text=decode(record["generated_ids"], enc)))
    write_json(work / "summary.json", dict(target=dict(loop_rate=run.loop_rate_target, stop_rate=run.stop_rate_target, min_loop_tokens=run.min_loop_tokens, copies=run.copies), results=summary))
    with (work / "samples.jsonl").open("w") as stream:
        for sample in samples:
            stream.write(json.dumps(sample, ensure_ascii=False) + "\n")
    print(json.dumps({key: {name: value[name] for name in ("records", "loop_rate", "turn_end_stop_rate", "cap_rate", "success") if name in value} for key, value in summary.items()}, indent=1), flush=True)
    return summary
