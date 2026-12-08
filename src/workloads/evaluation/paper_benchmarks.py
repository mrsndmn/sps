"""Score base-model completions with the paper SPS vLLM architecture."""
from collections import defaultdict
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import re

import pyarrow.parquet as pq

from workloads.evaluation import gsm8k_answers


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def hellaswag_text(text):
    return re.sub(r"\[.*?\]", "", text.strip().replace(" [title]", ". ")).replace("  ", " ")


def likelihood_question(name, doc):
    if name == "arc_easy":
        choices = doc["choices"]
        return "Question: " + doc["question"] + "\nAnswer:", choices["text"], choices["label"].index(doc["answerKey"])
    if name == "hellaswag":
        ctx = doc["activity_label"] + ": " + doc["ctx_a"] + " " + doc["ctx_b"].capitalize()
        return hellaswag_text(ctx), [hellaswag_text(c) for c in doc["endings"]], int(doc["label"])
    context, word = doc["text"].rsplit(" ", 1)
    return context, [word], 0


def mmlu_question(doc):
    options = "\n".join(f"{letter}. {choice}" for letter, choice in zip("ABCD", doc["choices"], strict=True))
    return f"{doc['question'].strip()}\n{options}\nAnswer:"


def fewshot_prefixes(task):
    if not task.shots:
        return {}
    examples = pq.read_table(task.path(task.examples_file)).to_pylist()
    if task.name == "gsm8k":
        return {"gsm8k": "".join(f"Question: {d['question']}\nAnswer: {d['answer']}\n\n"
                                 for d in examples[:task.shots])}
    subjects = defaultdict(list)
    for d in examples:
        subjects[d["subject"]].append(mmlu_question(d) + " " + "ABCD"[d["answer"]])
    if len(subjects) != 57 or any(len(ex) != task.shots for ex in subjects.values()):
        raise ValueError("Incomplete MMLU demonstration set")
    return {s: f"The following are multiple choice questions (with answers) about {s.replace('_', ' ')}.\n\n"
               + "\n\n".join(ex) + "\n\n" for s, ex in subjects.items()}


class Evaluator:
    def __init__(self, run, speculative_config=None, disable_log_stats=True):
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams

        self.run = run
        self.params = SamplingParams
        self.tokenizer = AutoTokenizer.from_pretrained(run.model, local_files_only=True)
        self.model = LLM(model=str(run.model), dtype="bfloat16", enforce_eager=True,
                         max_model_len=run.context, max_num_batched_tokens=run.context, max_num_seqs=1,
                         enable_chunked_prefill=False, enable_prefix_caching=False, async_scheduling=False,
                         attention_config={"backend": "TRITON_ATTN"}, kv_cache_memory_bytes=2 << 30,
                         speculative_config=speculative_config,
                         disable_log_stats=disable_log_stats)
        labels = [self.encode(" " + letter) for letter in "ABCD"]
        if any(len(ids) != 1 for ids in labels):
            raise ValueError("Expected single-token GPT-2 labels")
        self.labels = [ids[0] for ids in labels]
        self.gen_params = SamplingParams(temperature=0, max_tokens=run.generation_tokens, stop=["Question:"],
                                         allowed_token_ids=list(range(len(self.tokenizer))))

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def generate(self, prompts, params):
        return self.model.generate([{"prompt_token_ids": p} for p in prompts], params, use_tqdm=False)

    def score(self, name, doc, prefixes):
        if name in ("arc_easy", "hellaswag", "lambada_openai"):
            return self.likelihood(name, doc)
        if name == "mmlu":
            prompt = prefixes[doc["subject"]] + mmlu_question(doc)
            ids = self.encode(prompt)
            values = self.label_logprobs(prompt, zip("ABCD", self.labels, strict=True))
            best = max(range(4), key=values.__getitem__)
            return dict(correct=best == doc["answer"], predicted=best, gold=doc["answer"], scores=values,
                        subject=doc["subject"], prompt_tokens=len(ids))
        prompt = prefixes["gsm8k"] + "Question: " + doc["question"] + "\nAnswer:"
        ids = self.encode(prompt)
        result, = self.generate([ids[-(self.run.context - self.run.generation_tokens):]], self.gen_params)
        out = result.outputs[0]
        predicted, gold = gsm8k_answers.answer(out.text), gsm8k_answers.answer(doc["answer"])
        if gold is None:
            raise ValueError("Missing GSM8K reference answer")
        return dict(correct=predicted == gold, predicted=predicted, gold=gold, text=out.text,
                    finish_reason=out.finish_reason, prompt_tokens=len(ids))

    def label_logprobs(self, prompt, letter_ids):
        # Scored through prompt logprobs of each label appended to the prompt:
        # the pinned speculative-decoding runtime computes prompt logprobs from
        # the returned hidden rows (row-faithful), while sampled `logprob_token_ids`
        # requests return an empty logprobs list on the spec path (the rejection
        # sampler only gathers a top-k window). The appended label is the prompt's
        # own next token at the final position, so its logprob is always present.
        prefix = self.encode(prompt.rstrip())
        prompts, starts = [], []
        for letter, token in letter_ids:
            ids = self.encode(prompt + " " + letter)
            if ids[:len(prefix)] != prefix or len(ids) == len(prefix):
                raise ValueError("Ambiguous or empty continuation")
            start = len(prefix)
            if start == 0:
                ids = [self.tokenizer.eos_token_id] + ids
                start = 1
            trim = max(0, len(ids) - self.run.context + 1)
            if start <= trim:
                raise ValueError("Continuation exceeds context")
            starts.append(start - trim)
            prompts.append(ids[trim:])
        params = self.params(temperature=0, max_tokens=1, detokenize=False,
                             prompt_logprobs=1)
        scores = []
        for ids, start, result in zip(prompts, starts, self.generate(prompts, params), strict=True):
            continuation = list(zip(result.prompt_logprobs[start:], ids[start:], strict=True))
            scores.append(sum(entry[token].logprob for entry, token in continuation))
        return scores

    def likelihood(self, name, doc):
        context, choices, gold = likelihood_question(name, doc)
        prefix = self.encode(context.rstrip())
        prompts, params, starts = [], [], []
        for choice in choices:
            ids = self.encode(context + " " + choice)
            if ids[:len(prefix)] != prefix or len(ids) == len(prefix):
                raise ValueError("Ambiguous or empty continuation")
            start = len(prefix)
            if start == 0:
                ids = [self.tokenizer.eos_token_id] + ids
                start = 1
            trim = max(0, len(ids) - self.run.context + 1)
            if start <= trim:
                raise ValueError("Continuation exceeds context")
            starts.append(start - trim)
            prompts.append(ids[trim:])
            params.append(self.params(temperature=0, max_tokens=1, detokenize=False,
                                      prompt_logprobs=1))
        scores, greedy = [], []
        for ids, start, result in zip(prompts, starts, self.generate(prompts, params), strict=True):
            continuation = list(zip(result.prompt_logprobs[start:], ids[start:], strict=True))
            scores.append(sum(entry[token].logprob for entry, token in continuation))
            # lm-eval credits an observed token tied for the maximum under BF16.
            greedy.append(all(entry[token].logprob == max(p.logprob for p in entry.values())
                              for entry, token in continuation))
        if name == "lambada_openai":
            return dict(correct=greedy[0], loglikelihood=scores[0])
        predicted = max(range(len(choices)), key=lambda i: scores[i] / len(choices[i]))
        return dict(correct=predicted == gold, predicted=predicted, gold=gold, scores=scores)


def evaluate(run, work: Path, *, architecture="PaperSPSForCausalLM", engine=None, serving_source=None):
    config = json.loads((run.model / "config.json").read_text())
    if config["architectures"] != [architecture]:
        raise ValueError(f"Unexpected architecture in {run.model}")
    identity = dict(name=run.name, model_files={p.name: digest(p) for p in sorted(run.model.iterdir()) if p.is_file()},
                    worker_sha256=digest(Path(__file__)), runtime=run.runtime_commit,
                    gsm8k_scorer_sha256=digest(Path(gsm8k_answers.__file__)),
                    tasks=[asdict(t) for t in run.tasks],
                    data_files={str(t.path(f)): digest(t.path(f)) for t in run.tasks
                                for f in (t.file, t.examples_file) if f},
                    context=run.context, generation_tokens=run.generation_tokens, chunk_size=run.chunk_size)
    if serving_source is not None:
        sources = serving_source if isinstance(serving_source, (list, tuple)) else (serving_source,)
        h = sha256()
        for path in sorted(sources, key=lambda p: p.name):
            h.update(digest(path).encode())
        identity["serving_sha256"] = h.hexdigest()
    manifest = work / "protocol.json"
    if manifest.exists() and json.loads(manifest.read_text()) != identity:
        raise ValueError("Existing benchmark attempt used different inputs")
    write_json(manifest, identity)
    if engine is None:
        engine = Evaluator(run)
    summary = {}
    for task in run.tasks:
        docs = pq.read_table(task.path()).to_pylist()
        if len(docs) != task.count:
            raise ValueError(f"Incomplete {task.name} split: {len(docs)}")
        prefixes = fewshot_prefixes(task)
        folder = work / task.name
        folder.mkdir(exist_ok=True)
        correct = 0
        for first in range(0, len(docs), run.chunk_size):
            indices = range(first, min(len(docs), first + run.chunk_size))
            path = folder / f"{first:05d}.json"
            if path.exists():
                rows = json.loads(path.read_text())
            else:
                rows = [dict(index=i, **engine.score(task.name, docs[i], prefixes)) for i in indices]
                write_json(path, rows)
            if [r["index"] for r in rows] != list(indices) or any(type(r["correct"]) is not bool for r in rows):
                raise ValueError(f"Incomplete results in {path}")
            correct += sum(r["correct"] for r in rows)
            print(f"{run.name} {task.name} {indices.stop}/{len(docs)}", flush=True)
        summary[task.name] = dict(metric=task.metric, correct=correct, count=len(docs), value=correct / len(docs))
    write_json(work / "evaluated.json", summary)
