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

The only scored baseline for the frozen parent weights comes from the earlier
`ar-sps-qwen3-1.7b` family, which used a different harness at a shorter scoring
context, so it is a retention reference rather than a protocol-matched control.
That harness also scored the slot parent, which separates what the arms gained
against the base weights from what they gained against the checkpoint they were
frozen at.

| Benchmark | Qwen3-1.7B-Base | Slot parent | q_sps | qkv_sps |
|-----------|-----------------|-------------|-------|---------|
| arc_easy (acc_norm) | 0.68519 | 0.71549 | 0.71002 | 0.71002 |
| hellaswag (acc_norm) | 0.66371 | 0.65933 | 0.66152 | 0.66102 |
| lambada_openai (acc) | 0.63089 | 0.62527 | 0.64972 | 0.64545 |
| Mean of the three | 0.65993 | 0.66670 | 0.67375 | 0.67216 |

Both arms finish above the base on `arc_easy` (+0.0248) and `lambada_openai`
(+0.0188 and +0.0146) and marginally below it on `hellaswag` (-0.0022 and
-0.0027), giving +0.0138 and +0.0122 over the three shared benchmarks. Their
remaining two benchmarks have no usable baseline: the only base MMLU result was
scored with a different prompt, shot count and answer-selection rule, and the
base model was never given GSM8K, so a five-benchmark mean does not exist for it.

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

Against the base weights the arms retain rather than spend downstream accuracy,
but the harness difference is what that claim rests on and a matched baseline
would have to be scored under this family's own benchmark protocol. The one
movement the arms cannot claim is `arc_easy`: both finish below the checkpoint
they were frozen at by just over half a point, which is larger than any
difference the two arms show each other.

# Changelog

- 2026-12-03: Added matched slot projection training and benchmark jobs.
- 2026-12-07: Recorded the completed q_sps versus qkv_sps held-out and benchmark comparison.
- 2026-12-07: Recorded the base-model and slot-parent retention comparison for the shared benchmarks.
