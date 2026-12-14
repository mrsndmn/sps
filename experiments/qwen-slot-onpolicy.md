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

## Conclusions

At the short budget the on-policy corpus specializes the drafter to the frozen
teacher's own trajectories: a clear gain on on-policy held-out rows and a matching
loss on corpus rows. The short checkpoints pair one to one; the result shows the data
distribution moved the drafter, but not yet that task serving improves. The next
decision is the full run at equal compute (7 374 steps) and `spec_bench` serving on
the four tasks; a 50/50 mixture remains optional to test whether on-policy data adds
rather than replaces.

## Changelog

- 2026-12-14: family scaffolded (select / trace shards / pack), unit tests, no jobs
  submitted.
- 2026-12-14: added the `OnpolicyShort` 16-GPU short phase and `BaselineShortEval`
  cross-evaluation phase; both validation sets are scored at every milestone.
- 2026-12-15: recorded the on-policy and off-policy short cross-evaluation.
- 2026-12-15: added `OnpolicyTrain`, the full 7 374-step phase at the same budget
  as the off-policy baseline.
