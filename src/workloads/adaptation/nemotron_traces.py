"""Generate greedy on-policy traces and pack them into the anchored slot-MTP corpus."""

import hashlib
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from data.instruct_data import group_id
from workloads.adaptation import nemotron_corpus as corpus
from workloads.evaluation.paper_benchmarks import digest, write_json

RESERVED = ("<|", "<think>", "</think>")
GENERATE_BATCH = 4096


def _sha256(text):
    return hashlib.sha256(text.encode()).hexdigest()


def acceptance(text, finish_reason):
    """Rejection reason for a generated answer, or None when accepted (A10)."""
    if finish_reason != "stop":
        return "truncated"
    if not text.strip() or any(mark in text for mark in RESERVED):
        return "empty_or_malformed"
    return None


def _prompt_text(tokenizer, messages):
    """The non-thinking rendering of the prompt with the assistant header open."""
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def _download(data):
    from huggingface_hub import hf_hub_download

    return {
        domain: [
            hf_hub_download(data.dataset, name, repo_type="dataset", revision=data.revision)
            for name in data.files
            if Path(name).name.startswith(domain + "-")
        ]
        for domain in corpus.DOMAINS
    }


def select_split(data, work):
    """Run the corpus selection once and write prompt files as contiguous shards."""
    work = Path(work)
    files = _download(data)
    chosen = {}
    rejected = Counter()
    for domain, limit in zip(corpus.DOMAINS, data.limits, strict=True):
        extra = data.reserve if domain == "chat" else 0
        chosen[domain], counts = corpus.select(
            corpus.conversations(files[domain]), limit + extra, data.hash_salt
        )
        rejected.update(counts)
    items = [
        (domain, order, item)
        for domain in corpus.DOMAINS
        for order, item in enumerate(chosen[domain])
    ]
    per = (len(items) + data.shards - 1) // data.shards
    slices = [items[index * per : (index + 1) * per] for index in range(data.shards)]
    prompts_per_shard = []
    for index, part in enumerate(slices):
        path = work / f"shard-{index}.jsonl"
        with path.open("w") as stream:
            for domain, order, item in part:
                stream.write(
                    json.dumps(
                        {
                            "uuid": item.uuid,
                            "domain": domain,
                            "order": order,
                            "messages": item.messages[:-1],
                        }
                    )
                    + "\n"
                )
        prompts_per_shard.append(len(part))
    blobs = {
        Path(path).name: Path(path).resolve().name
        for paths in files.values()
        for path in paths
    }
    write_json(
        work / "selection.json",
        dict(
            dataset=data.dataset,
            revision=data.revision,
            shards=data.shards,
            blobs=blobs,
            selected={domain: len(chosen[domain]) for domain in corpus.DOMAINS},
            prompts_per_shard=prompts_per_shard,
            rejected=dict(rejected),
        ),
    )


def _stop_ids(tokenizer, snapshot):
    """Every eos token the model can emit, so a generated answer strips cleanly."""
    path = Path(snapshot) / "generation_config.json"
    if path.is_file():
        value = json.loads(path.read_text()).get("eos_token_id")
        if isinstance(value, list):
            return sorted(set(value))
        if isinstance(value, int):
            return [value]
    return [tokenizer.eos_token_id]


def _load_records(path):
    """Complete records already written, dropping a torn trailing fragment."""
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


def _rejected_counts(path):
    """Rejection reasons across the whole record file, including resumed writes."""
    counts = Counter()
    for record in _load_records(path):
        if record.get("rejected"):
            counts[record["rejected"]] += 1
    return dict(counts)


def generate(shard, work):
    """Generate greedy traces for one prompt shard and write its record file."""
    from transformers import AutoTokenizer

    work = Path(work)
    tokenizer = AutoTokenizer.from_pretrained(shard.snapshot)
    stop_ids = _stop_ids(tokenizer, shard.snapshot)
    prompts = [json.loads(line) for line in shard.prompts.open()]
    out_file = work / "records.jsonl"
    existing = _load_records(out_file)
    done = {record["uuid"] for record in existing}
    todo = [prompt for prompt in prompts if prompt["uuid"] not in done]
    if not todo:
        out_file.touch()
        write_json(
            work / "done.json",
            dict(shard=shard.index, records=len(prompts), rejected=_rejected_counts(out_file)),
        )
        return
    # Rewrite cleanly so a torn tail from a prior crash is gone and the file ends
    # with a newline before the next batches are appended.
    out_file.write_text("".join(json.dumps(record) + "\n" for record in existing))

    from vllm import LLM, SamplingParams

    engine = LLM(
        model=str(shard.snapshot),
        dtype="bfloat16",
        enforce_eager=True,
        max_model_len=shard.context,
        max_num_seqs=shard.concurrency,
        gpu_memory_utilization=0.9,
    )
    for start in range(0, len(todo), GENERATE_BATCH):
        batch = todo[start : start + GENERATE_BATCH]
        records = {}
        ready = []
        for prompt in batch:
            text = _prompt_text(tokenizer, prompt["messages"])
            ids = tokenizer(text, add_special_tokens=False)["input_ids"]
            sha = _sha256(text)
            if len(ids) >= shard.context:
                records[prompt["uuid"]] = dict(
                    uuid=prompt["uuid"],
                    domain=prompt["domain"],
                    order=prompt["order"],
                    prompt_sha256=sha,
                    finish_reason=None,
                    rejected="no_generation_room",
                )
            else:
                ready.append((prompt, ids, sha))
        if ready:
            params = [
                SamplingParams(
                    temperature=0,
                    max_tokens=shard.context - len(ids),
                    stop_token_ids=stop_ids,
                )
                for _, ids, _ in ready
            ]
            outputs = engine.generate(
                [{"prompt_token_ids": ids} for _, ids, _ in ready], params, use_tqdm=False
            )
            for (prompt, ids, sha), response in zip(ready, outputs, strict=True):
                out, = response.outputs
                token_ids = list(out.token_ids)
                if token_ids and token_ids[-1] in stop_ids:
                    token_ids = token_ids[:-1]
                text = tokenizer.decode(token_ids, skip_special_tokens=False).lstrip("\n")
                record = dict(
                    uuid=prompt["uuid"],
                    domain=prompt["domain"],
                    order=prompt["order"],
                    prompt_sha256=sha,
                    finish_reason=out.finish_reason,
                    rejected=acceptance(text, out.finish_reason),
                    generated_ids=token_ids,
                )
                if record["rejected"] is None:
                    record["messages"] = prompt["messages"] + [
                        {"role": "assistant", "content": text}
                    ]
                records[prompt["uuid"]] = record
        with out_file.open("a") as stream:
            for prompt in batch:
                stream.write(json.dumps(records[prompt["uuid"]]) + "\n")
    write_json(
        work / "done.json",
        dict(shard=shard.index, records=len(prompts), rejected=_rejected_counts(out_file)),
    )


def _percentiles(lengths):
    if not lengths:
        return dict(count=0)
    array = np.asarray(lengths, dtype=np.float64)
    return dict(
        count=len(array),
        min=float(array.min()),
        p25=float(np.percentile(array, 25)),
        median=float(np.percentile(array, 50)),
        p75=float(np.percentile(array, 75)),
        max=float(array.max()),
    )


def pack(run, work):
    """Pack the accepted traces into the same corpus format as `prepare()`."""
    from transformers import AutoTokenizer

    work = Path(work)
    tokenizer = AutoTokenizer.from_pretrained(run.snapshot)
    selection_path = run.root / "traces" / "prompts" / "selection.json"
    selection = json.loads(selection_path.read_text()) if selection_path.is_file() else {}

    per_domain = {
        domain: {"total": 0, "rejected": Counter(), "lengths": []}
        for domain in corpus.DOMAINS
    }
    slots = {domain: {} for domain in corpus.DOMAINS}
    for index in range(run.shards):
        path = run.root / "traces" / f"shard-{index}" / "records.jsonl"
        for line in path.open():
            record = json.loads(line)
            domain = record["domain"]
            per_domain[domain]["total"] += 1
            if record["rejected"] is not None:
                per_domain[domain]["rejected"][record["rejected"]] += 1
                slots[domain][record["order"]] = None
            else:
                slots[domain][record["order"]] = record

    # Accepted records in domain-major rank order; rejected ranks keep their slot
    # as None so partition's `index >= limit` reserve routing sees the original
    # selection rank, exactly as prepare() skips rendering-failure rows.
    ordered = [
        (domain, order, record)
        for domain in corpus.DOMAINS
        for order in sorted(slots[domain])
        if slots[domain][order] is not None
    ]
    for _, _, record in ordered:
        prompt_text = _prompt_text(tokenizer, record["messages"][:-1])
        if _sha256(prompt_text) != record["prompt_sha256"]:
            raise ValueError(f"Prompt mismatch for {record['uuid']}")
    encoded = corpus.encode_all(
        tokenizer,
        [SimpleNamespace(messages=record["messages"]) for _, _, record in ordered],
        run.workers,
    )

    chosen = {domain: [] for domain in corpus.DOMAINS}
    encoded_flat = []
    enc_index = 0
    for domain in corpus.DOMAINS:
        for order in sorted(slots[domain]):
            record = slots[domain][order]
            if record is None:
                chosen[domain].append(None)
                encoded_flat.append(None)
                continue
            row = encoded[enc_index]
            enc_index += 1
            if row is None:
                raise ValueError(f"Rendering failed for {record['uuid']}")
            ids, mask = row
            if not mask.any():
                raise ValueError(f"Empty assistant mask for {record['uuid']}")
            chosen[domain].append(
                SimpleNamespace(group=group_id(record["messages"]), uuid=record["uuid"])
            )
            encoded_flat.append((ids, mask))
            per_domain[domain]["lengths"].append(len(record["generated_ids"]))

    pools, reserve = corpus.partition(run, chosen, encoded_flat)
    needed = run.train_rows * run.context
    available = sum(len(ids) for rows in pools["train"].values() for ids, _ in rows)
    topup = 0
    while available < needed and reserve:
        row = reserve.popleft()
        pools["train"]["chat"].append(row)
        available += len(row[0])
        topup += 1

    packed = {
        split: corpus.pack(
            corpus.balanced(pools[split][domain] for domain in corpus.DOMAINS),
            run.context,
            run.train_rows if split == "train" else run.holdout_rows,
        )
        for split in corpus.SPLITS
    }
    sizes = {
        f"{split}{suffix}": corpus.write_rows(work / f"{split}{suffix}.bin", rows, index, dtype)
        for split, rows in packed.items()
        for suffix, index, dtype in (("", 0, np.uint32), (".mask", 1, np.uint8))
    }
    truncated_share = {
        domain: per_domain[domain]["rejected"]["truncated"] / max(1, per_domain[domain]["total"])
        for domain in corpus.DOMAINS
    }
    manifest = dict(
        dataset=run.dataset,
        revision=run.revision,
        blobs=selection.get("blobs", {}),
        model=str(run.snapshot),
        template=hashlib.sha256(tokenizer.chat_template.encode()).hexdigest(),
        context=run.context,
        train_rows=run.train_rows,
        holdout_rows=run.holdout_rows,
        limits=dict(zip(corpus.DOMAINS, run.limits, strict=True)),
        reserve=run.reserve,
        selected={domain: per_domain[domain]["total"] for domain in corpus.DOMAINS},
        topup=topup,
        shortfall_tokens=max(0, needed - available),
        conversations={
            split: {domain: len(rows) for domain, rows in by_domain.items()}
            for split, by_domain in pools.items()
        },
        tokens={
            split: {
                domain: int(sum(len(ids) for ids, _ in rows))
                for domain, rows in by_domain.items()
            }
            for split, by_domain in pools.items()
        },
        rows={split: len(rows) for split, rows in packed.items()},
        sizes=sizes,
        train_assistant_tokens=int(
            sum(int(np.frombuffer(mask, dtype=np.uint8).sum()) for _, mask in packed["train"])
        ),
        rejected={reason: int(count) for reason, count in sum(
            (per_domain[domain]["rejected"] for domain in corpus.DOMAINS), Counter()
        ).items()},
        truncated_share=truncated_share,
        response_lengths={
            domain: _percentiles(per_domain[domain]["lengths"])
            for domain in corpus.DOMAINS
        },
        sha256={name: digest(work / f"{name}.bin") for name in sizes},
    )
    write_json(work / "manifest.json", manifest)
    return manifest
