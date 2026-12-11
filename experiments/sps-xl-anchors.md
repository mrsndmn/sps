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

Not run yet. The probe of each arm is queued on two nodes of two GPUs; the training
phase of an arm opens once its own probe has passed.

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
