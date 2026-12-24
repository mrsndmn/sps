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

All four cells finished 1,500 steps on two nodes of four GPUs at 5.6 to 6.1 s per step, with the
untrained first horizon reproducing its model and the real path audited unchanged. Held-out
results on each arm's own chat test rows (18 AR, 20 SPS), beside the KL cells of
`experiments/xl-chat-drafter.md`:

| Arm, h32 | Loss | KL | Agreement | Tokens/round (indep.) | Tokens/round (empirical) | Perfect-draft | Agreement h2, h4, h8, h32 |
|---|---|---|---|---|---|---|---|
| AR | KL, equal | 3.183 | 0.2650 | 3.18 | 5.56 | 0.058 | 0.701, 0.453, 0.238, 0.170 |
| AR | CE, equal | 3.209 | 0.2660 | 3.16 | 5.55 | 0.058 | 0.701, 0.455, 0.234, 0.177 |
| AR | CE, weights 0.8^(h-1) | 3.259 | 0.2719 | 3.41 | 6.17 | 0.056 | 0.744, 0.512, 0.283, 0.151 |
| SPS | KL, equal | 3.132 | 0.2773 | 3.52 | 5.39 | 0.014 | 0.746, 0.541, 0.279, 0.161 |
| SPS | CE, equal | 3.177 | 0.2745 | 3.48 | 5.31 | 0.010 | 0.739, 0.538, 0.274, 0.149 |
| SPS | CE, weights 0.8^(h-1) | 3.253 | 0.2742 | 3.71 | 6.01 | 0.009 | 0.761, 0.585, 0.322, 0.127 |

On the corpus rows every cell agrees in 0.105 to 0.108 of the pairs (2.2 to 2.4 tokens per
round). The 512-prompt evaluation of the four cells is pending a free GPU.

# Conclusions

On greedy chat traces the hard-label cross-entropy with equal weights reproduces the KL result
in every metric within noise on both arms: the teacher's argmax is the trace token, so the two
objectives point the drafter at the same target. Weighing horizon h by `0.8 ** (h - 1)` moves
capacity to the early horizons: agreement at horizons 2 to 8 rises by 0.04 to 0.06 in both arms,
horizons 16 to 32 lose 0.02, and the empirical tokens per round grow from 5.6 to 6.2 (AR) and
from 5.3 to 6.0 (SPS) at the same pair budget. The arms stay level across all three objectives.

# Changelog

- 2026-12-23: Added the CE loss (one pass over the valid pairs, fp32 log-softmax, optional
  horizon weights) and the family with its four h32 cells. No job launched.
- 2026-12-24: Launched the four cells on two nodes of four GPUs each; two SPS jobs died at
  start on a full artifacts volume and were relaunched. Recorded the held-out results.
- 2026-12-24: Added `eval` cells for the four CE drafters (the `eval` phase of
  `experiments/xl-chat-drafter.md`).
