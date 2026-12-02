## Hypothesis

A longer-context causal transformer can match the validation loss of zero-window SPS at the same estimated training FLOPs.

## Setup

`training.train.main` uses the recipes in `Standard8k.experiment_configs()`.

## Results

Standard S published its comparison and final checkpoints. On the shared 4096-token
validation stream, its NLL was 2.98781 at the SPS token budget and 2.85189 at
the matched estimated FLOP budget. SPS S finished at 2.84166. Standard S also
reached 2.83964 on its native 8192-token validation.

## Conclusions

At S scale, SPS had the lower final NLL on the shared validation stream by
0.01023 at matched estimated compute. At equal data the gap was 0.14615; the
Standard checkpoint at that point was still on its learning-rate plateau,
whereas SPS had completed its decay.

## Changelog

- 2026-12-01 — Added corpus preparation, short probes and matched training recipes.
- 2026-12-03 — Recorded the Standard S comparison and final validation results.
