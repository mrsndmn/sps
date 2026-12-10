"""Nemotron v2 chat, math and code packed into fixed rows with assistant masks."""

from bisect import bisect_right
from collections import Counter, deque
import hashlib
import heapq
import multiprocessing
from pathlib import Path
import re
from typing import NamedTuple

import numpy as np

from data.instruct_data import group_id, split_for
from workloads.evaluation.paper_benchmarks import digest, write_json

DOMAINS = ("chat", "math", "code")
SPLITS = ("train", "val", "test")
ROLES = ("system", "user", "assistant")
THINKING = re.compile(r"\s*<think>.*?</think>\s*", re.S)
RESERVED = ("<|", "<think>", "</think>")
HEADER = "<|im_start|>"
TURN_END = "<|im_end|>\n"
EMPTY_THINKING = "<think>\n\n</think>\n\n"
_TOKENIZER = None


class Selected(NamedTuple):
    rank: int
    order: int
    uuid: str
    messages: list
    group: str


def clean(messages):
    """Alternating user/assistant conversation without reasoning blocks, or None."""
    if not isinstance(messages, list) or len(messages) < 2:
        return None
    if any(
        not isinstance(message, dict)
        or message.get("role") not in ROLES
        or not isinstance(message.get("content"), str)
        or message.get("tool_calls")
        for message in messages
    ):
        return None
    body = messages[1:] if messages[0]["role"] == "system" else messages
    if (
        len(body) < 2
        or len(body) % 2
        or any(
            message["role"] != ("user" if index % 2 == 0 else "assistant")
            for index, message in enumerate(body)
        )
    ):
        return None
    cleaned = []
    for message in messages:
        content = message["content"]
        if message["role"] == "assistant":
            content = THINKING.sub(" ", content)
        content = content.strip()
        if not content or any(mark in content for mark in RESERVED):
            if content or message["role"] != "system":
                return None
            continue
        cleaned.append({"role": message["role"], "content": content})
    return cleaned


def assistant_spans(text, roles):
    """Character spans [start, end) of assistant output in a non-thinking Qwen3 rendering."""
    spans, cursor = [], 0
    for role in roles:
        header = HEADER + role + "\n"
        if not text.startswith(header, cursor):
            raise ValueError(f"Expected the {role} header at offset {cursor}")
        cursor += len(header)
        if role == "assistant":
            if text.startswith(EMPTY_THINKING, cursor):
                cursor += len(EMPTY_THINKING)
            start = cursor
        end = text.index(TURN_END, cursor)
        cursor = end + len(TURN_END)
        if role == "assistant":
            spans.append((start, cursor))
    if cursor != len(text):
        raise ValueError("Trailing text after the last turn")
    return spans


def encode(tokenizer, messages):
    """Token ids of the non-thinking rendering and the assistant-output mask."""
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False, enable_thinking=False
    )
    spans = assistant_spans(text, [message["role"] for message in messages])
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    starts = [start for start, _ in spans]
    mask = []
    for start, _ in encoded["offset_mapping"]:
        index = bisect_right(starts, start) - 1
        mask.append(int(index >= 0 and start < spans[index][1]))
    return np.asarray(encoded["input_ids"], dtype=np.uint32), np.asarray(mask, dtype=np.uint8)


def conversations(paths):
    """(uuid, messages) of every row of the given parquet files."""
    import pyarrow.parquet as pq

    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(
            batch_size=256, columns=["uuid", "messages"]
        ):
            for example in batch.to_pylist():
                yield example.get("uuid") or "", example.get("messages")


def select(items, limit, salt):
    """The `limit` conversations with the lowest hash keys, lowest first, and rejections.

    Repeated prompts stay: the source carries several answers to one prompt and
    the recipe samples rows. The prompt group only decides the split later, so
    answers to one prompt never straddle train and held-out rows.
    """
    rejected = Counter()
    chosen = []
    for order, (uuid, messages) in enumerate(items):
        cleaned = clean(messages)
        if cleaned is None:
            rejected["unsupported"] += 1
            continue
        rank = int(hashlib.sha256((salt + uuid).encode()).hexdigest()[:16], 16)
        item = Selected(rank, order, uuid, cleaned, group_id(cleaned))
        if len(chosen) < limit:
            heapq.heappush(chosen, (-rank, order, item))
        elif (-rank, order) > chosen[0][:2]:
            heapq.heapreplace(chosen, (-rank, order, item))
            rejected["beyond_limit"] += 1
        else:
            rejected["beyond_limit"] += 1
    chosen.sort(key=lambda entry: (-entry[0], entry[1]))
    return [item for _, _, item in chosen], rejected


def balanced(streams):
    """Draw next from the stream that is furthest behind its share of the total tokens."""
    queues = [deque(stream) for stream in streams]
    totals = [sum(len(ids) for ids, _ in queue) for queue in queues]
    left = totals[:]
    while any(queues):
        domain = max(
            (index for index, queue in enumerate(queues) if queue),
            key=lambda index: left[index] / max(1, totals[index]),
        )
        item = queues[domain].popleft()
        left[domain] -= len(item[0])
        yield item


def pack(conversations, context, limit):
    """The first `limit` rows of `context` tokens cut from the concatenated stream."""
    tokens, assistant, offset, rows = bytearray(), bytearray(), 0, []
    for ids, mask in conversations:
        if len(ids) != len(mask):
            raise ValueError("Tokens and assistant mask differ in length")
        tokens += ids.tobytes()
        assistant += mask.tobytes()
        while offset + context <= len(assistant) and len(rows) < limit:
            start, end = offset * 4, (offset + context) * 4
            rows.append((tokens[start:end], bytes(assistant[offset : offset + context])))
            offset += context
        if len(rows) >= limit:
            break
        if offset > 64 << 20:
            tokens, assistant, offset = tokens[offset * 4 :], assistant[offset:], 0
    return rows


def _encode(item):
    try:
        return encode(_TOKENIZER, item.messages)
    except ValueError:
        return None


def encode_all(tokenizer, items, workers):
    global _TOKENIZER
    _TOKENIZER = tokenizer
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        return pool.map(_encode, items, chunksize=64)


def write_rows(path, rows, index, dtype):
    """Write one column of packed rows as a flat array and return its length."""
    parts = [np.frombuffer(row[index], dtype=dtype) for row in rows]
    np.concatenate(parts or [np.zeros(0, dtype)]).tofile(path)
    return int(sum(map(len, parts)))


def partition(data, chosen, encoded):
    """Route encoded rows by prompt group; rows beyond a limit wait as reserve.

    Only train-assigned conversations may later top the corpus up, so a prompt
    never has answers in both training and held-out rows.
    """
    pools = {split: {domain: [] for domain in DOMAINS} for split in SPLITS}
    reserve, start = deque(), 0
    for domain, limit in zip(DOMAINS, data.limits, strict=True):
        pairs = zip(
            chosen[domain], encoded[start : start + len(chosen[domain])], strict=True
        )
        start += len(chosen[domain])
        for index, (item, row) in enumerate(pairs):
            if row is None:
                continue
            split = split_for(
                item.group, data.split_salt, data.train_fraction, data.val_boundary
            )
            if index >= limit:
                if split == "train":
                    reserve.append(row)
                continue
            pools[split][domain].append(row)
    return pools, reserve


def prepare(data, work):
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    work = Path(work)
    tokenizer = AutoTokenizer.from_pretrained(data.snapshot)
    files = {
        domain: [
            hf_hub_download(data.dataset, name, repo_type="dataset", revision=data.revision)
            for name in data.files
            if Path(name).name.startswith(domain + "-")
        ]
        for domain in DOMAINS
    }
    chosen, rejected = {}, Counter()
    for domain, limit in zip(DOMAINS, data.limits, strict=True):
        extra = data.reserve if domain == "chat" else 0
        chosen[domain], counts = select(
            conversations(files[domain]), limit + extra, data.hash_salt
        )
        rejected.update(counts)
    items = [item for domain in DOMAINS for item in chosen[domain]]
    encoded = encode_all(tokenizer, items, data.workers)
    rejected["rendering"] = sum(row is None for row in encoded)
    pools, reserve = partition(data, chosen, encoded)

    needed = data.train_rows * data.context
    available = sum(
        len(ids) for rows in pools["train"].values() for ids, _ in rows
    )
    topup = 0
    # Conversations held back from the chat limit are spent last, so the first
    # rows keep the selected balance even when the corpus cannot reach the target.
    while available < needed and reserve:
        row = reserve.popleft()
        pools["train"]["chat"].append(row)
        available += len(row[0])
        topup += 1
    packed = {
        split: pack(
            balanced(pools[split][domain] for domain in DOMAINS),
            data.context,
            data.train_rows if split == "train" else data.holdout_rows,
        )
        for split in SPLITS
    }
    sizes = {
        f"{split}{suffix}": write_rows(work / f"{split}{suffix}.bin", rows, index, dtype)
        for split, rows in packed.items()
        for suffix, index, dtype in (("", 0, np.uint32), (".mask", 1, np.uint8))
    }
    manifest = dict(
        dataset=data.dataset,
        revision=data.revision,
        blobs={Path(path).name: Path(path).resolve().name for paths in files.values() for path in paths},
        model=str(data.snapshot),
        template=hashlib.sha256(tokenizer.chat_template.encode()).hexdigest(),
        context=data.context,
        train_rows=data.train_rows,
        holdout_rows=data.holdout_rows,
        limits=dict(zip(DOMAINS, data.limits, strict=True)),
        reserve=data.reserve,
        topup=topup,
        shortfall_tokens=max(0, needed - available),
        selected={domain: len(chosen[domain]) for domain in DOMAINS},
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
        rejected=dict(rejected),
        sha256={name: digest(work / f"{name}.bin") for name in sizes},
    )
    write_json(work / "manifest.json", manifest)
    return manifest
