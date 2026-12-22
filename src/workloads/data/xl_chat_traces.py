"""On-policy chat traces of the instruction-tuned XL models, packed for the anchored drafters."""
import collections
import json
from pathlib import Path
import time

import numpy as np

from data.chat_template import encode_prompt, encoding, template_digest
from experiments.xl_chat_data import ChatCorpus
from experiments.xl_chat_drafter import ChatTracePrompts
from workloads.adaptation.sps_xl_onpolicy import register_vllm_models
from workloads.data.xl_chat_corpus import INSPECT_KEYS, inspect_batch, ngrams, ood_prompts, pack, select, user_texts
from workloads.evaluation.paper_benchmarks import digest, write_json
from workloads.evaluation.xl_chat_eval import ALLOWED_TOKENS, BATCH, STOP_IDS, records

SPLITS = ("train", "val", "test")


def choose_trace_prompts(candidates, users_of, messages_of, forbidden, enc, run, used_groups=()):
    """Fresh chat prompts in conversation-hash order: one per group, decontaminated, short enough.

    No group that the SFT corpus used for training or held out is reused. The first
    `heldout_prompts` go to validation and the next ones to test; the rest train.
    """
    chosen, seen = [], set(used_groups)
    wanted = run.heldout_prompts * 2 + run.train_prompts
    for index in candidates:
        group = index[1]
        if group in seen:
            continue
        if any(ngrams(text, run.ngram) & forbidden for text in users_of(index[0])):
            continue
        turns = messages_of(index[0])
        first_user = next(i for i, message in enumerate(turns) if message["role"] == "user")
        prompt = turns[: first_user + 1]
        if len(encode_prompt(prompt, enc)) > run.max_prompt_tokens:
            continue
        seen.add(group)
        chosen.append(dict(index=len(chosen), shard=len(chosen) % run.shards, group=group, messages=prompt))
        if len(chosen) == wanted:
            break
    if len(chosen) < wanted:
        raise RuntimeError(f"Only {len(chosen)} trace prompts for {wanted}")
    for record in chosen[: run.heldout_prompts]:
        record["split"] = "val"
    for record in chosen[run.heldout_prompts : 2 * run.heldout_prompts]:
        record["split"] = "test"
    for record in chosen[2 * run.heldout_prompts :]:
        record["split"] = "train"
    return chosen


def select_prompts(run: ChatTracePrompts, work):
    """Prompts from the smoltalk conversations that the SFT corpus left unused."""
    from datasets import load_dataset

    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset(run.dataset, "all", revision=run.revision, split="train")
    corpus = ChatCorpus()
    inspected_rows = dataset.map(
        inspect_batch, batched=True, batch_size=256, num_proc=run.workers,
        fn_kwargs=dict(context=run.context), desc="inspect", remove_columns=dataset.column_names,
    )
    inspected = [{key: row[key] for key in INSPECT_KEYS} for row in inspected_rows]
    messages = dataset["messages"]
    users = [user_texts(m) if row["reason"] is None else [] for m, row in zip(messages, inspected, strict=True)]
    robots = load_dataset(corpus.no_robots, revision=corpus.no_robots_revision, split="test")
    ood, _ = ood_prompts(robots, corpus)
    forbidden_texts = [text for turns in ood for text in user_texts(turns)]
    chosen = select(inspected, users, forbidden_texts, corpus)
    used = set(chosen["train"]) | set(chosen["loop"]) | set(chosen["validation"])
    used_groups = {inspected[index]["group"] for index in used}
    candidates = sorted(
        ((index, inspected[index]["group"]) for index, row in enumerate(inspected) if row["reason"] is None and index not in used),
        key=lambda item: inspected[item[0]]["conversation"],
    )
    prompts = choose_trace_prompts(candidates, lambda i: users[i], lambda i: messages[i], chosen["forbidden"], encoding(), run, used_groups)
    with (work / "prompts.jsonl").open("w") as stream:
        for record in prompts:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    splits = collections.Counter(record["split"] for record in prompts)
    manifest = dict(
        dataset=run.dataset, revision=run.revision, template_digest=template_digest(), context=run.context,
        max_prompt_tokens=run.max_prompt_tokens, shards=run.shards, ngram=run.ngram,
        sft_train=len(chosen["train"]), used_groups=len(used_groups), unused_candidates=len(candidates), counts=dict(splits),
        sizes={"prompts.jsonl": (work / "prompts.jsonl").stat().st_size},
        sha256={"prompts.jsonl": digest(work / "prompts.jsonl")},
    )
    write_json(work / "manifest.json", manifest)
    print(json.dumps(dict(counts=dict(splits), unused_candidates=len(candidates))), flush=True)
    return manifest


def generate(run, work):
    """Greedy chat answers of one arm's SFT export for one shard of the trace prompts."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    if (run.runtime / "source-commit.txt").read_text().strip() != run.runtime_commit:
        raise RuntimeError("Unexpected vLLM runtime revision")
    prompts = [prompt for prompt in records(run.prompts_file) if prompt["shard"] == run.index]
    out_file = work / "records.jsonl"
    existing = records(out_file) if out_file.is_file() else []
    done = {record["index"] for record in existing}
    todo = [prompt for prompt in prompts if prompt["index"] not in done]
    out_file.write_text("".join(json.dumps(record) + "\n" for record in existing))
    began = time.monotonic()
    if todo:
        from vllm import LLM, SamplingParams

        register_vllm_models()

        enc = encoding()
        engine = LLM(
            model=str(run.export), dtype="bfloat16", max_model_len=run.context, max_num_seqs=run.concurrency,
            gpu_memory_utilization=run.gpu_memory_utilization, enforce_eager=run.enforce_eager,
            attention_config={"backend": "TRITON_ATTN"}, skip_tokenizer_init=True, disable_log_stats=True,
        )
        params = SamplingParams(temperature=0, max_tokens=run.max_tokens, stop_token_ids=list(STOP_IDS), allowed_token_ids=ALLOWED_TOKENS, detokenize=False)
        for start in range(0, len(todo), BATCH):
            batch = todo[start : start + BATCH]
            inputs = []
            for prompt in batch:
                ids = encode_prompt(prompt["messages"], enc)
                if len(ids) > run.context - run.max_tokens:
                    raise ValueError(f"Prompt {prompt['index']} leaves no room for the generation")
                inputs.append(dict(prompt_token_ids=ids, prompt_tokens=len(ids)))
            outputs = engine.generate([{"prompt_token_ids": item["prompt_token_ids"]} for item in inputs], params, use_tqdm=False)
            lines = []
            for prompt, item, response in zip(batch, inputs, outputs, strict=True):
                out, = response.outputs
                ids = list(out.token_ids)
                stop = None
                if out.finish_reason == "stop":
                    named = out.stop_reason if isinstance(out.stop_reason, int) else None
                    last = ids[-1] if ids and ids[-1] in STOP_IDS else None
                    stop = named if named in STOP_IDS else last if last in STOP_IDS else STOP_IDS[-1]
                lines.append(json.dumps(dict(index=prompt["index"], split=prompt["split"], prompt_tokens=item["prompt_tokens"], generated_ids=ids, finish_reason=out.finish_reason, stop_token=stop)) + "\n")
            with out_file.open("a") as stream:
                stream.writelines(lines)
            print(json.dumps(dict(name=run.name, done=min(start + len(batch), len(todo)), total=len(todo), seconds=round(time.monotonic() - began, 1))), flush=True)
    rows = records(out_file)
    finish = collections.Counter(f"{record['finish_reason']}:{record['stop_token']}" for record in rows)
    write_json(work / "done.json", dict(name=run.name, records=len(rows), expected=len(prompts), finish=dict(finish), generated_tokens=sum(len(r["generated_ids"]) for r in rows), seconds=time.monotonic() - began, runtime_commit=run.runtime_commit))


def pack_traces(prompt_records, record_by_index, enc, context):
    """Prompt plus the model's own answer as one conversation per record, packed into rows."""
    packed = {}
    for split in SPLITS:
        conversations = []
        for prompt in prompt_records:
            if prompt["split"] != split:
                continue
            record = record_by_index[prompt["index"]]
            prompt_ids = encode_prompt(prompt["messages"], enc)
            if len(prompt_ids) != record["prompt_tokens"]:
                raise ValueError(f"Prompt {prompt['index']} changed since generation")
            generated = record["generated_ids"]
            ids, mask = [*prompt_ids, *generated], [*([0] * len(prompt_ids)), *([1] * len(generated))]
            # `<|endoftext|>` joins conversations inside a row; leave it one token of room.
            conversations.append((ids[: context - 1], mask[: context - 1]))
        tokens, masks = pack(conversations, context) if conversations else (np.zeros((0, context), dtype=np.uint16), np.zeros((0, context), dtype=np.uint8))
        packed[split] = (tokens, masks)
    return packed


def pack_traces_job(run, work):
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    enc = encoding()
    prompts = records(run.prompts_file)
    by_index = {}
    for shard in run.shard_outputs:
        done = json.loads((shard / "done.json").read_text())
        rows = records(shard / "records.jsonl")
        if len(rows) != done["expected"]:
            raise RuntimeError(f"Incomplete shard {shard}")
        for record in rows:
            if record["index"] in by_index:
                raise ValueError(f"Duplicate trace {record['index']}")
            by_index[record["index"]] = record
    if set(by_index) != {prompt["index"] for prompt in prompts}:
        raise RuntimeError("The shards do not cover every trace prompt")
    packed = pack_traces(prompts, by_index, enc, run.context)
    names = [f"{split}{suffix}" for split in SPLITS for suffix in (".bin", ".mask.bin")]
    rows = {split: int(len(packed[split][0])) for split in SPLITS}
    for split in SPLITS:
        packed[split][0].tofile(work / f"{split}.bin")
        packed[split][1].tofile(work / f"{split}.mask.bin")
    manifest = dict(
        arm=run.arm, context=run.context, prompt_tokens_max=run.context // 2, template_digest=template_digest(),
        generated_tokens=sum(len(r["generated_ids"]) for r in by_index.values()),
        finish_reasons=dict(collections.Counter(f"{r['finish_reason']}:{r['stop_token']}" for r in by_index.values())),
        rows=rows,
        supervised_tokens={split: int(packed[split][1].sum()) for split in SPLITS},
        prompts_sha256=digest(run.prompts_file),
        sizes={name: (work / name).stat().st_size for name in names},
        sha256={name: digest(work / name) for name in names},
    )
    write_json(work / "manifest.json", manifest)
    print(json.dumps(dict(rows=rows, supervised=manifest["supervised_tokens"], generated=manifest["generated_tokens"])), flush=True)
    return manifest
