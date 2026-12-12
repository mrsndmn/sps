# Hypothesis

Pretraining with predict tokens makes a transformer easier to turn into an
Orthrus-like drafter. Two equally pretrained from-scratch models, a causal one and
an SPS one, get the same anchored draft: trainable copies of the query, key and
value projections of every frozen block, one embedding per horizon, a causal mask
over the horizons and KL against the model's own frozen predictions on its
pretraining corpus. The SPS arm starts every horizon embedding from its pretrained
predict-token embedding, the causal arm from the mean token embedding. If the SPS
pretraining transfers, its arm reaches a lower held-out KL and a higher agreement
at the same short budget.

The ablation repeats both arms with the trainable set of Orthrus: a copy of the
output projection of every block joins the query, key and value copies. These
models have no attention norms, so nothing else can join. If the missing output
projection held the deeper horizons back, the `qkvon` cells reach a lower held-out
KL and a higher agreement at horizons 2 to 8 than the first cells, on the same rows
and anchors.

# Setup

Training function: `workloads.adaptation.sps_xl_anchors.train`.

Draft model: `workloads.adaptation.sps_xl_draft.Draft`; `TwinnedDraft` for the
`qkvon-ar` and `qkvon-sps` cells.

# Results

Both probes passed on two nodes of two GPUs, four ranks in total. The stand-in check
agreed with each model's own prediction at every anchor, with a largest log-prob drift of
0.056 for the causal arm and 0.054 for the SPS arm. A step took 11.5 s in the causal arm
and 12.7 s in the SPS arm, each row gave 1,020 valid anchor-horizon pairs, and peak memory
was 38.7 and 41.1 GiB per GPU.

Both 300-step runs finished on the same two nodes at 11.6 s and 12.6 s per step, with the
real path audited unchanged. They share the data order and the sampled anchors, so their
scores pair one to one on 32 held-out rows (32,649 anchor-horizon pairs). The untrained
drafters are measured on the same rows.

| Arm | Held-out KL | Greedy agreement with teacher | Tokens per verify round |
|-----|-------------|-------------------------------|-------------------------|
| Causal, untrained | 7.566 | 0.045 | 1.25 |
| SPS, untrained | 5.287 | 0.170 | 2.03 |
| Causal, 300 steps | 2.877 | 0.255 | 2.27 |
| SPS, 300 steps | 2.949 | 0.263 | 2.40 |

Tokens per verify round is the expected number the base model would commit, one plus the
running products of the per-horizon agreements, with the first draft read from horizon 1.

Agreement by horizon after 300 steps, horizons 1 to 8: causal 0.860, 0.383, 0.222, 0.141,
0.126, 0.113, 0.094, 0.103; SPS 0.949, 0.381, 0.213, 0.141, 0.126, 0.112, 0.091, 0.089.
KL at the first horizon is 0.107 for the causal arm and 0.012 for the SPS arm; at horizons
2 to 8 the SPS arm's KL is higher, by 0.07 to 0.14 at every horizon. Before training the
SPS drafter already agrees with its teacher at the first horizon in 99.6% of pairs at a KL
below 0.001 and stays at chance beyond it, while the causal drafter starts at 0.238.
Training lowers the SPS first horizon to 0.949 and raises its horizons 2 to 8 to the causal
arm's level. Validation KL falls from 3.153 to 2.854 in the causal arm and from 3.226 to
2.950 in the SPS arm, changing by less than 0.001 over the last 50 steps in both. Greedy
top-1 against the corpus text is 0.154 and 0.157, with each teacher at 0.49.

The `qkvon` cells repeat both arms with the output projection copies, on one instance of two
GPUs. Their probes passed: the stand-in check agreed with each model's own prediction at
every anchor, with the same largest log-prob drift as the first cells, 0.056 for the causal
cell and 0.054 for the SPS cell, because every output copy starts at the frozen projection.
A step took 22.8 s in the causal cell and 24.8 s in the SPS cell, twice the first cells' time
on half the ranks, each row gave 1,020 valid anchor-horizon pairs, and peak memory was 41.6
and 44.0 GiB per GPU against 38.7 and 41.1 before.

Both 300-step runs of the `qkvon` cells finished on one instance at 22.9 s and 24.9 s per
step, with the backbone audited unchanged. They share the rows and the sampled anchors with
the first cells, so the four scores pair one to one on the same 32,649 pairs.

| Cell | Held-out KL | Greedy agreement with teacher | Tokens per verify round |
|-----|-------------|-------------------------------|-------------------------|
| Causal, q, k, v copies | 2.877 | 0.255 | 2.27 |
| Causal, with output projection copies | 2.827 | 0.262 | 2.31 |
| SPS, q, k, v copies | 2.949 | 0.263 | 2.40 |
| SPS, with output projection copies | 2.905 | 0.265 | 2.39 |

The output projection copies lower the held-out KL by 0.050 in the causal cell and by 0.044 in
the SPS cell, and raise the agreement by 0.007 and 0.002. Agreement by horizon with the copies,
horizons 1 to 8: causal 0.871, 0.397, 0.234, 0.149, 0.128, 0.114, 0.095, 0.102; SPS 0.933,
0.387, 0.226, 0.144, 0.129, 0.112, 0.094, 0.092. At horizons 2 to 8 the causal cell gains up
to 0.014 in agreement, losing 0.001 at the last horizon, and its KL is 0.03 to 0.09 lower at
every horizon; the SPS cell gains up to 0.013 in agreement and its KL is 0.03 to 0.08 lower,
while its first horizon falls from 0.949 to 0.933 and its KL there rises from 0.012 to 0.022.
Validation KL ends at 2.804 and 2.906 against 2.854 and 2.950, flat over the last 25 steps.
Greedy top-1 against the corpus text is 0.158 and 0.161, with each teacher at 0.49.

Scored row by row with the same anchors, the KL gain holds on every one of the 32 held-out
rows in both cells, by 0.016 to 0.091. The agreement gain holds on 26 rows of 32 in the causal
cell and on 20 in the SPS cell, so only the causal one is consistent across rows.

# Conclusions

Pretraining with predict tokens transfers to the anchored drafter, but only as a solved
first horizon. The SPS arm starts with its first draft matching the teacher without any
training and ends the short budget 0.09 ahead in first-horizon agreement, which is the
whole of its lead of 0.13 tokens per verify round. The deeper horizons are learned no
faster and no better than on the causal model: their agreement is equal within 0.014 and
their KL is slightly worse. The first horizon also drifts away from its pretrained solution
during training, from 0.996 to 0.949, so the shared projection copies have to serve the
pretrained first horizon and the new deeper horizons at once.

The output projection copies help a little and change nothing between the arms. The
held-out KL falls by about 0.05 in both cells, on every held-out row, and every horizon but
the last gains in agreement, but these gains are far smaller than what still separates the
drafter from its teacher at horizons 2 to 8. The gain in agreement is consistent across
rows only in the causal cell. The SPS arm's lead stays confined to the first horizon, 0.933
against 0.871 with the copies; from horizon 2 on the two cells agree within 0.010 and the
SPS KL is higher at every horizon. At this budget the missing output projection is not what
held the deeper horizons back. The two runs had half the ranks of the first ones, which
changes only how long a step takes.

These are in-domain estimates on pretraining rows under independent greedy acceptance,
not task-level speedups, and KL is taken against a different teacher in each arm, so
agreement is the cleaner cross-arm measure. Both curves are flat at the end of this budget
under its short schedule. The next questions are whether a longer budget with a matching
schedule separates the arms at horizons 2 to 8, and whether the first horizon can keep its
pretrained solution while the others learn.

# Changelog

- 2026-12-11: Recorded the two 300-step runs and the untrained drafters of both arms.
- 2026-12-11: Added the family. Two passes per group of rows: the frozen model
  runs its own forward and its block inputs and final states are kept, then the
  horizon rows attend the real-row keys and values through the trainable copies.
  The real path is never trained and is fingerprinted before and after a run.
- 2026-12-11: The causal control is the final causal checkpoint at equal training
  FLOPs, past its learning-rate cooldown.
- 2026-12-11: A stand-in check opens every worker: with copies equal to the
  frozen weights, a first-horizon row must reproduce the model's own prediction
  at the anchor. A causal row holds its own key in place of the anchor's real
  key; a slot row keeps a key of its own.
- 2026-12-11: Anchors are never document ends, and a pair is scored only when its
  whole gap, the predicted token included, lies in the anchor's document.
- 2026-12-11: Both probes passed and the 300-step runs of both arms were queued.
- 2026-12-12: Added the `qkvon-ar` and `qkvon-sps` cells. Their drafter also trains
  a copy of the output projection of every block, the trainable set of Orthrus for
  a model without attention norms. Everything else is shared with the first cells,
  and each cell's full run needs its own probe. The untrained drafters of the new
  cells equal those of the first cells, because every copy starts at the frozen
  weight.
- 2026-12-12: The family runs on one instance of two GPUs, because four are not
  available in the cluster. A rank now takes half of each step's batch instead of a
  quarter; the data order, the anchors and the loss are unchanged, and a step takes
  about twice the time.
- 2026-12-12: Both `qkvon` probes passed on one instance of two GPUs and their
  300-step runs were queued from the same commit.
- 2026-12-12: Recorded the two 300-step runs of the `qkvon` cells beside the first cells.
