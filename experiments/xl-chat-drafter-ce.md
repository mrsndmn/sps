# Hypothesis

Training the h32 chat drafters with the hard-label cross-entropy of the released Orthrus code
instead of KL distillation, with and without a horizon weight of `0.8 ** (h - 1)`, raises the
greedy agreement and the tokens per round of both arms on their own chat traces.

# Setup

Training function: `workloads.adaptation.sps_xl_onpolicy_train.train` with `loss="ce"`
(`block_ce` in `workloads.adaptation.slot_anchors`), launched by the `train` phases of
`XlChatDrafterCE.experiment_configs()`: `ar` and `sps` arms, 32 horizons with 32 anchors, on the
same chat traces and SFT checkpoints as `xl-chat-drafter`, 1500 steps on two nodes of four GPUs.
The `h32-ce` cells weigh every horizon equally; the `h32-cew` cells weigh horizon h by
`0.8 ** (h - 1)`.

# Results

Pending.

# Conclusions

Pending.

# Changelog

- 2026-12-23: Added the CE loss (one pass over the valid pairs, fp32 log-softmax, optional
  horizon weights) and the family with its four h32 cells. No job launched.
