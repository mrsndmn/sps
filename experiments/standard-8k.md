## Hypothesis

A longer-context causal transformer can match the validation loss of zero-window SPS at the same estimated training FLOPs.

## Setup

`training.train.main` uses the recipes in `Standard8k.experiment_configs()`.

## Results

All three Standard controls completed and published their comparison and final
checkpoints. NLL is on the shared 4096-token validation stream; `final` is the
Standard checkpoint at the matched estimated FLOP budget, `equal data` is the
checkpoint at the SPS token budget, and `native` is the final checkpoint scored
at full 8192-token context.

| Scale | SPS final | Standard final | Gap | Standard equal data | Gap | Standard native |
|-------|-----------|----------------|-----|---------------------|-----|-----------------|
| S     | 2.84166   | 2.85189        | 0.01023 | 2.98781         | 0.14615 | 2.83964         |
| M     | 2.61470   | 2.63260        | 0.01790 | 2.78869         | 0.17398 | 2.61949         |
| XL    | 2.40944   | 2.42939        | 0.01994 | 2.60369         | 0.19425 | 2.41516         |

## Conclusions

SPS kept the lower shared-stream NLL at every scale, and its margin at matched
estimated compute widened slowly with scale, from 0.01023 at S to 0.01994 at XL.
The equal-data gaps are an order of magnitude larger, but partly schedule
artefact: at that checkpoint Standard was still on its learning-rate plateau
while SPS had already completed its decay. The native column is not comparable
to the shared stream — a doubled context scores more tokens with more history —
so it must not be read as Standard overtaking SPS, even though at S it lands
within 0.002 of the SPS 4096-token figure. The claim these controls support is
the narrow one: at matched estimated FLOPs, two 4096-context SPS passes beat one
full-attention pass over twice the context.

## Changelog

- 2026-12-01 — Added corpus preparation, short probes and matched training recipes.
- 2026-12-03 — Recorded the Standard S comparison and final validation results.
- 2026-12-07 — Recorded the Standard M and XL results; the controls are complete at all three scales.
