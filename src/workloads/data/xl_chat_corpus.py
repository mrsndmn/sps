"""Build the chat corpus: validate, split, decontaminate and pack smoltalk under the template."""
import collections
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from data.chat_template import EOS_ID, encode, encode_prompt, encoding, template_digest, validate
from workloads.evaluation.paper_benchmarks import digest, write_json

INSPECT_KEYS = ("reason", "tokens", "supervised", "prompt_tokens", "group", "conversation")
_ENCODER = None


def normalize(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def group_id(messages):
    """Conversations that open with the same first user turn share one group."""
    first = next(m["content"] for m in messages if m["role"] == "user")
    return hashlib.sha256(normalize(first).encode()).hexdigest()


def split_value(group, salt):
    return int(hashlib.sha256((salt + group).encode()).hexdigest()[:16], 16) / 2**64


def ngrams(text, n):
    words = normalize(text).split()
    return {tuple(words[index : index + n]) for index in range(len(words) - n + 1)}


def user_texts(messages):
    return [m["content"] for m in messages if m["role"] == "user"]


def inspect_conversation(messages, enc, context):
    """Token counts and hashes of one conversation, or its rejection reason."""
    try:
        validate(messages)
        ids, mask = encode(messages, enc)
        prompt_tokens = len(encode_prompt(messages, enc))
    except (ValueError, KeyError, TypeError, AttributeError):
        return dict(reason="invalid")
    if len(ids) + 1 > context:
        return dict(reason="too_long", tokens=len(ids) + 1)
    return dict(
        reason=None,
        tokens=len(ids) + 1,
        supervised=int(sum(mask)),
        prompt_tokens=prompt_tokens,
        group=group_id(messages),
        conversation=hashlib.sha256(np.asarray(ids, dtype=np.uint16).tobytes()).hexdigest(),
    )


def _encoder():
    global _ENCODER
    if _ENCODER is None:
        _ENCODER = encoding()
    return _ENCODER


def inspect_batch(batch, context):
    rows = [inspect_conversation(messages, _encoder(), context) for messages in batch["messages"]]
    return {key: [row.get(key) for row in rows] for key in INSPECT_KEYS}


def encode_batch(batch):
    encoded = [encode(messages, _encoder()) for messages in batch["messages"]]
    return dict(ids=[ids for ids, _ in encoded], mask=[mask for _, mask in encoded])


def select(inspected, users, forbidden_texts, run):
    """Held-out prompts, validation chats and the train list, all in conversation-hash order."""
    valid = [index for index, row in enumerate(inspected) if row["reason"] is None]
    heldout = sorted(
        (index for index in valid if split_value(inspected[index]["group"], run.split_salt) < run.heldout_fraction),
        key=lambda index: inspected[index]["conversation"],
    )
    promptable = [index for index in heldout if inspected[index]["prompt_tokens"] <= run.max_prompt_tokens]
    if len(promptable) < run.loop_prompts:
        raise RuntimeError(f"Only {len(promptable)} held-out prompts fit {run.max_prompt_tokens} tokens for {run.loop_prompts} prompts")
    loop = promptable[: run.loop_prompts]
    chosen = set(loop)
    validation = [index for index in heldout if index not in chosen][: run.validation_conversations]
    if len(validation) < run.validation_conversations:
        raise RuntimeError(f"Only {len(validation)} held-out conversations for {run.validation_conversations} validation chats")
    forbidden = set()
    for index in loop + validation:
        for text in users[index]:
            forbidden |= ngrams(text, run.ngram)
    for text in forbidden_texts:
        forbidden |= ngrams(text, run.ngram)
    heldout_set = set(heldout)
    candidates = sorted((index for index in valid if index not in heldout_set), key=lambda index: inspected[index]["conversation"])
    seen, train, contaminated = set(), [], 0
    for index in candidates:
        conversation = inspected[index]["conversation"]
        if conversation in seen:
            continue
        seen.add(conversation)
        if any(ngrams(text, run.ngram) & forbidden for text in users[index]):
            contaminated += 1
            continue
        train.append(index)
        if len(train) == run.train_conversations:
            break
    if len(train) < run.train_conversations:
        raise RuntimeError(f"Only {len(train)} clean train conversations for {run.train_conversations}")
    return dict(loop=loop, validation=validation, train=train, contaminated=contaminated, candidates=len(candidates), forbidden_ngrams=len(forbidden), forbidden=forbidden)


def pack(conversations, context):
    """Conversations joined by `<|endoftext|>` into rows; padding is `<|endoftext|>` with mask 0."""
    rows, masks, row, mask = [], [], [], []
    for ids, item_mask in conversations:
        ids, item_mask = [*ids, EOS_ID], [*item_mask, 0]
        if len(ids) > context:
            raise ValueError("Conversation longer than the row")
        if len(row) + len(ids) > context:
            rows.append([*row, *([EOS_ID] * (context - len(row)))])
            masks.append([*mask, *([0] * (context - len(mask)))])
            row, mask = [], []
        row, mask = [*row, *ids], [*mask, *item_mask]
    if row:
        rows.append([*row, *([EOS_ID] * (context - len(row)))])
        masks.append([*mask, *([0] * (context - len(mask)))])
    return np.asarray(rows, dtype=np.uint16), np.asarray(masks, dtype=np.uint8)


def fit_prompts(prompt_lists, enc, max_prompt_tokens):
    """The prompts whose rendered generation prompt fits the budget, and how many do not."""
    kept = [turns for turns in prompt_lists if len(encode_prompt(turns, enc)) <= max_prompt_tokens]
    return kept, len(prompt_lists) - len(kept)


def first_user_turns(rows):
    """Each conversation up to and including its first user turn."""
    turns_list = []
    for row in rows:
        turns = row["messages"]
        first_user = next(i for i, m in enumerate(turns) if m["role"] == "user")
        turns_list.append(turns[: first_user + 1])
    return turns_list


def ood_prompts(robots, run):
    """The out-of-distribution prompts of a corpus and how many were too long to generate from."""
    kept, dropped = fit_prompts(first_user_turns(robots), encoding(), run.max_prompt_tokens)
    return kept[: run.ood_prompts], dropped


def percentiles(values):
    array = np.asarray(values, dtype=np.float64)
    return dict(count=int(len(array)), min=float(array.min()), p25=float(np.percentile(array, 25)), median=float(np.percentile(array, 50)), p75=float(np.percentile(array, 75)), p90=float(np.percentile(array, 90)), max=float(array.max()))


def prepare(run, work):
    """The corpus job: inspect every smoltalk conversation, select, encode and pack."""
    from datasets import load_dataset

    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset(run.dataset, "all", revision=run.revision, split="train")
    inspected_rows = dataset.map(
        inspect_batch, batched=True, batch_size=256, num_proc=run.workers,
        fn_kwargs=dict(context=run.context), desc="inspect", remove_columns=dataset.column_names,
    )
    inspected = [
        {key: row[key] for key in INSPECT_KEYS}
        for row in inspected_rows
    ]
    messages = dataset["messages"]
    users = [user_texts(m) if row["reason"] is None else [] for m, row in zip(messages, inspected, strict=True)]

    robots = load_dataset(run.no_robots, revision=run.no_robots_revision, split="test")
    ood, ood_dropped = ood_prompts(robots, run)
    forbidden_texts = [text for turns in ood for text in user_texts(turns)]

    chosen = select(inspected, users, forbidden_texts, run)
    order = chosen["train"] + chosen["validation"]
    encoded_rows = dataset.select(order).map(encode_batch, batched=True, batch_size=256, num_proc=run.workers, desc="encode", remove_columns=dataset.column_names)
    encoded = list(zip(encoded_rows["ids"], encoded_rows["mask"], strict=True))
    train_encoded, val_encoded = encoded[: len(chosen["train"])], encoded[len(chosen["train"]) :]

    files = {}
    for split, conversations in (("train", train_encoded), ("val", val_encoded)):
        tokens, masks = pack(conversations, run.context)
        tokens.tofile(work / f"{split}.bin")
        masks.tofile(work / f"{split}.mask.bin")
        files[split] = dict(rows=int(len(tokens)), supervised_tokens=int(masks.sum()))

    loop_records = [
        dict(index=index, source="smoltalk", messages=messages[item][:-1], group=inspected[item]["group"])
        for index, item in enumerate(chosen["loop"])
    ]
    ood_records = [dict(index=index, source="no_robots", messages=turns) for index, turns in enumerate(ood)]
    for name, records in (("prompts.jsonl", loop_records), ("prompts-no-robots.jsonl", ood_records)):
        with (work / name).open("w") as stream:
            for record in records:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")

    reasons = collections.Counter(row["reason"] or "kept" for row in inspected)
    train_lengths = [inspected[index]["tokens"] for index in chosen["train"]]
    names = ["train.bin", "train.mask.bin", "val.bin", "val.mask.bin", "prompts.jsonl", "prompts-no-robots.jsonl"]
    manifest = dict(
        dataset=run.dataset,
        revision=run.revision,
        no_robots=run.no_robots,
        no_robots_revision=run.no_robots_revision,
        template_digest=template_digest(),
        split_salt=run.split_salt,
        heldout_fraction=run.heldout_fraction,
        ngram=run.ngram,
        context=run.context,
        counts=dict(
            seen=len(inspected), **reasons, heldout=len(chosen["loop"]) + len(chosen["validation"]),
            train_candidates=chosen["candidates"], train=len(chosen["train"]), contaminated=chosen["contaminated"],
            forbidden_ngrams=chosen["forbidden_ngrams"], validation=len(chosen["validation"]),
            loop_prompts=len(chosen["loop"]), ood_prompts=len(ood), ood_prompts_dropped=ood_dropped,
        ),
        rows={split: files[split]["rows"] for split in files},
        supervised_tokens={split: files[split]["supervised_tokens"] for split in files},
        train_conversation_tokens=percentiles(train_lengths),
        sizes={name: (work / name).stat().st_size for name in names},
        sha256={name: digest(work / name) for name in names},
    )
    write_json(work / "manifest.json", manifest)
    print(json.dumps(dict(rows=manifest["rows"], counts=manifest["counts"])), flush=True)
    return manifest
