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

# Setup

Training function: `workloads.adaptation.sps_xl_anchors.train`.

Draft model: `workloads.adaptation.sps_xl_draft.Draft`.

# Results

Both probes passed on two nodes of two GPUs, four ranks in total. The stand-in check
agreed with each model's own prediction at every anchor, with a largest log-prob drift of
0.056 for the causal arm and 0.054 for the SPS arm. A step took 11.5 s in the causal arm
and 12.7 s in the SPS arm, each row gave 1,020 valid anchor-horizon pairs, and peak memory
was 38.7 and 41.1 GiB per GPU. The 300-step runs are queued, one per arm, and project to
about 65–70 minutes each.

# Conclusions

To be written after the runs.

# Changelog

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
