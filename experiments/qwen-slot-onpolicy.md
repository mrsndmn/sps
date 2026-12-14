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
`OnpolicyShort` on the 16-GPU short phase. `BaselineShortEval` cross-evaluates the
off-policy short checkpoint on both held-out sets with
`workloads.adaptation.qwen_slot_orthrus.evaluate_checkpoint`.

## Results

Not run yet.

## Conclusions

TBD.

## Changelog

- 2026-12-14: family scaffolded (select / trace shards / pack), unit tests, no jobs
  submitted.
- 2026-12-14: added the `OnpolicyShort` 16-GPU short phase and `BaselineShortEval`
  cross-evaluation phase; both validation sets are scored at every milestone.
