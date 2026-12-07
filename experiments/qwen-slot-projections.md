# Hypothesis

Learning separate SPS queries helps prediction from frozen AR representations. Separate slot keys and values may improve how each query uses its own slot.

# Setup

Training function: `workloads.adaptation.qwen_slot.train`.

# Results

Both arms completed probe, training and benchmarks and published every artifact,
with the full test set scored on each benchmark. The arms share the parent
checkpoint, seed, row range and step count, so their held-out sequences pair one
to one.

| Held-out stream | q_sps | qkv_sps |
|-----------------|-------|---------|
| Next-token NLL | 2.51931 | 2.51049 |
| KL to the frozen parent | 0.017751 | 0.010060 |
| Trainable parameters | 117,442,560 | 234,883,072 |

Slot keys and values improved both held-out measures: 0.0088 nats of NLL (paired
SE 0.0005, better on 228 of 256 sequences) and 0.0077 nats of KL (paired SE
0.0002, better on 256 of 256). The training validation stream agrees — `qkv_sps`
is lower at every one of the 24 checkpoints, ending at 2.35461 against 2.36309.

Downstream accuracy is flat in comparison.

| Benchmark | q_sps | qkv_sps | Difference |
|-----------|-------|---------|------------|
| arc_easy (acc_norm) | 0.71002 | 0.71002 | 0.00000 |
| hellaswag (acc_norm) | 0.66152 | 0.66102 | -0.00050 |
| lambada_openai (acc) | 0.64972 | 0.64545 | -0.00427 |
| mmlu (acc) | 0.62356 | 0.62584 | +0.00228 |
| gsm8k (exact_match_strict) | 0.64140 | 0.64519 | +0.00379 |
| Mean | 0.65724 | 0.65750 | +0.00026 |

# Conclusions

Learning slot keys and values moves held-out prediction quality in the right
direction and leaves benchmark accuracy where it was; the largest single-benchmark
difference is under half a point and one benchmark is an exact tie. The arms are
not parameter-matched — unlocking keys and values exactly doubles the trained
projections — so the loss gap mixes the intervention with added capacity and
cannot yet be attributed to how a query reads its own slot. A parameter-matched
control would settle it. The other half of the hypothesis, that training the
queries helps at all, is not answerable from this family: the earliest published
checkpoint is already 128 steps in and no frozen-parent arm was scored on the
held-out stream. Adding that arm is the cheaper next step, since both runs already
prove the parent path stays untouched and therefore share a KL reference.

# Changelog

- 2026-12-03: Added matched slot projection training and benchmark jobs.
- 2026-12-07: Recorded the completed q_sps versus qkv_sps held-out and benchmark comparison.
