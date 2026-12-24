# qwen-slot-onpolicy

## Hypothesis

Greedy (T=0) on-policy traces of the frozen `Qwen/Qwen3-1.7B` on the
Nemotron-v2 prompts already selected for `qwen_slot_orthrus`, packed into the
same corpus format, let anchored slot-MTP train on the model's own responses
(Orthrus-style) in a paired comparison with the corpus-trained runs.

## Setup

`QwenSlotOnpolicy.experiment_configs()` — `TraceSelect` (one `select()` pass into
contiguous per-shard prompt files), eight `TraceShard` vLLM generation jobs and one
`TracePack` job. Workers live in `src/workloads/adaptation/nemotron_traces.py`.

Training function: `workloads.adaptation.qwen_slot_orthrus.train`, run by
`OnpolicyShort` on the 16-GPU short phase and `OnpolicyTrain` on the full
equal-compute phase (7 374 steps, 2.45 epochs over the on-policy corpus).
`BaselineShortEval` cross-evaluates the off-policy short checkpoint on both
held-out sets with `workloads.adaptation.qwen_slot_orthrus.evaluate_checkpoint`.

## Results

The 16-GPU short run of `distinct_causal` on the on-policy corpus finished (300 steps
at 10.6 s median per step, 63 min) and the off-policy short checkpoint was
cross-evaluated on the same 32 on-policy val/test rows. On the matched test rows:

| Model | Eval set | KL | Agreement | Tokens per round |
|-------|----------|----|-----------|------------------|
| off-policy short | corpus test | 4.028 | 0.1693 | 2.95 |
| on-policy short | corpus test | 4.418 | 0.1503 | 2.82 |
| off-policy short | on-policy test | 4.004 | 0.1735 | 3.02 |
| on-policy short | on-policy test | 3.618 | 0.2030 | 3.23 |

On the on-policy test rows the on-policy run gains 0.030 in agreement and 0.21 tokens
per verify round, at KL lower by 0.39 nats. The gain sits at horizons 2–8 (+0.046 to
+0.071 agreement) while horizon 1 is unchanged (+0.0004). On the off-policy corpus
test rows the same checkpoint loses 0.019 agreement and 0.13 tokens per round
(horizons 2–8 by 0.024–0.047). Validation curves on both sets are still rising at
step 300: on-policy val agreement 0.150 -> 0.198, corpus val 0.129 -> 0.157.

The full 7 374-step run finished (median 10.5 s per step, two and a half epochs over
the on-policy corpus). Selected validation milestones (on-policy val / corpus val):

| Step | On-policy val agreement | On-policy val tokens/round | Corpus val agreement | Corpus val tokens/round |
|---|---|---|---|---|
| 1000 | 0.2483 | 3.617 | 0.1796 | 2.996 |
| 3000 | 0.2969 | 3.861 | 0.1986 | 3.073 |
| 5000 | 0.3174 | 3.952 | 0.2062 | 3.104 |
| 6000 | 0.3226 | 3.967 | 0.2058 | 3.109 |
| 7374 | 0.3238 | 3.979 | 0.2062 | 3.106 |

On the 32 matched held-out test rows:

| Model | Eval set | KL | Agreement | Tokens per round |
|-------|----------|----|-----------|------------------|
| off-policy full | corpus test | 3.497 | 0.2476 | 3.40 |
| on-policy full | corpus test | 4.189 | 0.2009 | 3.12 |
| on-policy full | on-policy test | 2.941 | 0.3302 | 3.94 |

The full run confirms and widens the short-run split: on on-policy test rows it gains
+0.156 agreement and +0.92 tokens per round over the off-policy full baseline's
corpus-test numbers, and +0.127 agreement / +0.71 tokens per round over its own
300-step short checkpoint (0.2030, 3.23). On corpus test rows it stays below the
off-policy full baseline (-0.047 agreement, -0.28 tokens per round). Validation
curves on both sets flatten after step 5000; the corpus val curve turns slightly up
in KL after step 5000 (4.045 at 5000 to 4.055 at 7374).

## Conclusions

At equal compute the on-policy corpus specializes the drafter to the frozen teacher's
own trajectories: it is much better on on-policy held-out rows (+0.156 agreement,
+0.92 tokens per round against the off-policy baseline's corpus-test reference) and
worse on off-policy corpus rows (-0.047 agreement, -0.28 tokens per round). The gain
is concentrated at horizons 2-8 and grows through the full budget. This is a
distribution match, not yet a task-speed result: `spec_bench` serving on GSM8K,
MATH-500, HumanEval and MBPP decides whether real prompts benefit, and a 50/50
mixture remains the way to test whether on-policy data adds rather than replaces
off-policy data.

## Changelog

- 2026-12-14: family scaffolded (select / trace shards / pack), unit tests, no jobs
  submitted.
- 2026-12-14: added the `OnpolicyShort` 16-GPU short phase and `BaselineShortEval`
  cross-evaluation phase; both validation sets are scored at every milestone.
- 2026-12-15: recorded the on-policy and off-policy short cross-evaluation.
- 2026-12-15: added `OnpolicyTrain`, the full 7 374-step phase at the same budget
  as the off-policy baseline.
- 2026-12-15: recorded the completed full on-policy run and its held-out comparison.
