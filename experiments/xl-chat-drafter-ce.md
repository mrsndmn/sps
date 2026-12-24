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
round). The `eval` phase on the 512 held-out chat prompts (16 anchors, 32 horizons, 512 pairs per
row; each model's own greedy answers) gives, beside the KL cells:

| Arm | Loss | KL | Agreement | Tokens/round (indep.) | Tokens/round (empirical) | Perfect-draft | Agreement h2, h4, h8, h16, h32 |
|---|---|---|---|---|---|---|---|
| AR | KL, equal | 3.150 | 0.2718 | 3.27 | 5.48 | 0.041 | 0.725, 0.466, 0.264, 0.186, 0.159 |
| AR | CE, equal | 3.185 | 0.2705 | 3.25 | 5.47 | 0.041 | 0.726, 0.465, 0.263, 0.186, 0.156 |
| AR | CE, weights 0.8^(h-1) | 3.248 | 0.2752 | 3.51 | 5.91 | 0.031 | 0.766, 0.530, 0.293, 0.169, 0.136 |
| SPS | KL, equal | 3.195 | 0.2627 | 3.30 | 5.13 | 0.026 | 0.721, 0.475, 0.266, 0.165, 0.132 |
| SPS | CE, equal | 3.233 | 0.2619 | 3.27 | 5.12 | 0.026 | 0.723, 0.476, 0.261, 0.166, 0.131 |
| SPS | CE, weights 0.8^(h-1) | 3.280 | 0.2689 | 3.51 | 5.56 | 0.021 | 0.762, 0.535, 0.297, 0.156, 0.114 |

The SPS answers were regenerated for this evaluation (median 192 tokens, loops in 7.6% of the
prompts); the AR answers are those of the earlier evaluation.

# Conclusions

On greedy chat traces the hard-label cross-entropy with equal weights reproduces the KL result
in every metric within noise on both arms: the teacher's argmax is the trace token, so the two
objectives point the drafter at the same target. Weighing horizon h by `0.8 ** (h - 1)` moves
capacity to the early horizons: on the 512 prompts agreement at horizons 2 to 8 rises by 0.03 to
0.06 in both arms, horizons 16 to 32 lose 0.02, and the empirical tokens per round grow by 0.43
on each arm (5.48 to 5.91 for AR, 5.13 to 5.56 for SPS) at the same pair budget, 20% over the
eight-horizon drafters. The arms stay level across all three objectives.

# Changelog

- 2026-12-23: Added the CE loss (one pass over the valid pairs, fp32 log-softmax, optional
  horizon weights) and the family with its four h32 cells. No job launched.
- 2026-12-24: Launched the four cells on two nodes of four GPUs each; two SPS jobs died at
  start on a full artifacts volume and were relaunched. Recorded the held-out results.
- 2026-12-24: Added `eval` cells for the four CE drafters (the `eval` phase of
  `experiments/xl-chat-drafter.md`) and recorded the 512-prompt evaluation of all six h32 cells.
