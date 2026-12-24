"""The 512-prompt held-out evaluation of a chat drafter on its chat model's own answers."""
import json
from pathlib import Path
import time

import numpy as np

from data.chat_template import EOS_ID, encode_prompt, encoding, template_digest
from workloads.adaptation.sps_xl_anchors import build_draft
from workloads.adaptation.sps_xl_draft import load_backbone
from workloads.adaptation.sps_xl_onpolicy_train import identity, validate
from workloads.evaluation.loops import record_metrics, summarize
from workloads.evaluation.paper_benchmarks import digest, write_json
from workloads.evaluation.xl_chat_eval import records

PROMPTS = 512


def evaluation_rows(prompts, answer_by_index, enc, context):
    """One row per prompt: the rendered prompt, the model's answer, EOS padding; mask on the answer."""
    rows = np.full((len(prompts), context), EOS_ID, dtype=np.uint16)
    masks = np.zeros((len(prompts), context), dtype=np.uint8)
    metrics = []
    for index, prompt in enumerate(prompts):
        answer = answer_by_index[prompt["index"]]
        prompt_ids = encode_prompt(prompt["messages"], enc)
        if len(prompt_ids) != answer["prompt_tokens"]:
            raise ValueError(f"Prompt {prompt['index']} changed since generation")
        generated = answer["generated_ids"]
        full = (prompt_ids + generated)[: context - 1]
        rows[index, : len(full)] = full
        # A full-length answer is cut with its row; the mask follows the same cut.
        masks[index, : len(full)] = ([0] * len(prompt_ids) + [1] * len(generated))[: len(full)]
        metrics.append(record_metrics(generated))
    return rows, masks, summarize(metrics)


def evaluate(run, work):
    import torch

    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    enc = encoding()
    prompts = records(run.prompts_file)[:PROMPTS]
    folder = run.generations
    done = json.loads((folder / "done.json").read_text())
    answers = records(folder / "records.jsonl")
    if len(answers) != done["records"] or {a["index"] for a in answers} < {p["index"] for p in prompts}:
        raise RuntimeError("The generation does not cover every evaluation prompt")
    rows, masks, answer_stats = evaluation_rows(prompts, {a["index"]: a for a in answers}, enc, run.context)
    device = torch.device("cuda", 0)
    backbone = load_backbone(run.checkpoint, device)
    draft = build_draft(backbone, run).to(device)
    state = torch.load(run.draft, map_location="cpu", weights_only=True)
    names = dict(draft.named_parameters())
    if set(state["trainable"]) != {n for n, p in names.items() if p.requires_grad}:
        raise RuntimeError("Trainable mismatch")
    with torch.no_grad():
        for name, value in state["trainable"].items():
            names[name].copy_(value)
    began = time.monotonic()
    score = validate(backbone, draft, rows, masks, run, device)
    result = dict(
        identity=identity(run), drafter=run.draft.relative_to(run.root).as_posix(), drafter_sha256=digest(run.draft),
        generation_sha256=digest(folder / "records.jsonl"), prompts_sha256=digest(run.prompts_file),
        template_digest=template_digest(), rows=len(rows), anchors=run.anchors, horizons=run.horizons,
        answers=dict(loop_rate=answer_stats["loop_rate"], loop_token_share=answer_stats["loop_token_share"], length=answer_stats["length"]),
        score=score, seconds=time.monotonic() - began,
    )
    write_json(work / "result.json", result)
    print(json.dumps(dict(name=run.name, agreement=score["agreement"], tokens_per_round=score["tokens_per_round"], tokens_per_round_empirical=score["tokens_per_round_empirical"], perfect_draft=score["perfect_draft"], seconds=round(result["seconds"]))), flush=True)
    return result
