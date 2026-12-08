"""Multiple-choice label scoring through prompt logprobs continuations.

The pinned spec-decode runtime ignores sampled `logprob_token_ids`, so the
mmlu branch scores the four labels as prompt-logprobs continuations instead.
"""

from types import SimpleNamespace

import pytest

from workloads.evaluation.paper_benchmarks import Evaluator


class Engine(Evaluator):
    """Fake evaluator: each word is one token, letters are single-token words."""

    def __init__(self, scores, context=4096):
        self.scores = scores
        self.labels = [ord(l) for l in "ABCD"]
        self.run = SimpleNamespace(context=context)
        self.tokenizer = SimpleNamespace(eos_token_id=0)
        self.params = lambda **kwargs: dict(kwargs)
        self.calls = []

    def encode(self, text):
        return [ord(w) if len(w) == 1 else sum(ord(c) for c in w) for w in text.split(" ")]

    def generate(self, prompts, params):
        results = []
        for ids in prompts:
            entry = {ids[-1]: SimpleNamespace(logprob=self.scores[ids[-1]])}
            results.append(SimpleNamespace(prompt_logprobs=[None] * (len(ids) - 1) + [entry]))
        self.calls.append((prompts, params))
        return results


def test_label_logprobs_scores_each_appended_letter():
    engine = Engine({65: -0.5, 66: -1.5, 67: -2.5, 68: -3.5})
    prompt = "Which is prime?\nA. 2\nB. 4\nAnswer:"
    prefix = engine.encode(prompt)
    values = engine.label_logprobs(prompt, zip("ABCD", engine.labels, strict=True))
    assert values == [-0.5, -1.5, -2.5, -3.5]
    prompts, params = engine.calls[0]
    assert params == dict(temperature=0, max_tokens=1, detokenize=False, prompt_logprobs=1)
    assert len(prompts) == 4
    assert [p[-1] for p in prompts] == [ord(l) for l in "ABCD"]
    assert all(p[:-1] == prefix for p in prompts)


def test_label_logprobs_trims_long_prompts_from_the_front():
    engine = Engine({65: -0.5, 66: -1.5, 67: -2.5, 68: -3.5}, context=10)
    prompt = " ".join(["w"] * 40) + " Answer:"
    values = engine.label_logprobs(prompt, zip("ABCD", engine.labels, strict=True))
    assert values == [-0.5, -1.5, -2.5, -3.5]
    prompts, _ = engine.calls[0]
    # Each prompt keeps context - 1 tokens; the label token survives the trim.
    assert all(len(p) == 9 and p[-1] == ord(l) for p, l in zip(prompts, "ABCD", strict=True))


class MergingEngine(Engine):
    def encode(self, text):
        # The label letter merges into the previous token, so there is no
        # separate continuation to score.
        return [1, 2, 3] if text else [1, 2]


def test_label_logprobs_rejects_ambiguous_continuations():
    engine = MergingEngine({65: -0.5, 66: -1.5, 67: -2.5, 68: -3.5})
    with pytest.raises(ValueError, match="Ambiguous or empty continuation"):
        engine.label_logprobs("Answer:", zip("ABCD", engine.labels, strict=True))


def test_mmlu_score_uses_letter_logprobs_and_keeps_result_shape():
    engine = Engine({65: -0.5, 66: -1.5, 67: -2.5, 68: -3.5})
    doc = dict(subject="math", question="Which is prime?",
               choices=["2", "4", "6", "8"], answer=0)
    result = engine.score("mmlu", doc, {"math": ""})
    assert result["correct"] is True
    assert result["predicted"] == 0 and result["gold"] == 0
    assert result["scores"] == [-0.5, -1.5, -2.5, -3.5]
    assert result["subject"] == "math"
    assert result["prompt_tokens"] > 0
