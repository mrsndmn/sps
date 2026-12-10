# Hypothesis

An Orthrus-style training recipe transfers to frozen-backbone slot drafting. With anchors
sampled on assistant answers, full-vocabulary KL against the frozen teacher and 32 horizons,
the slot rows learn drafts that the base model accepts while the real path stays bitwise
frozen. A single predict embedding shared by all horizons, with a causal or a bidirectional
mask, may match or beat a separate embedding per horizon.

# Setup

Data preparation: `workloads.adaptation.nemotron_corpus.prepare`.

Training function: `workloads.adaptation.qwen_slot_orthrus.train`.

# Results

The first corpus preparation kept one conversation per first user prompt. That removed most
of math and code, where the source carries several rows per prompt, and packed 317,852 train
rows of 0.65B tokens, 80% of them chat, against the 471,952-row target. The selection now
samples rows as the recipe does.

The rebuilt corpus holds 471,952 train rows of 2048 tokens, 0.97B in total, with 2,048
validation and 2,048 test rows. By tokens the train stream is 59% chat, 25% code and 16%
math; 65.5% of its tokens are assistant output. No training run has finished.

# Conclusions

Pending.

# Changelog

- 2026-12-10: Added the anchored slot family — Nemotron v2 chat, math and code preparation
  with assistant masks, the anchored forward with causal and bidirectional masks,
  full-vocabulary KL, slots-only checkpoints and the named launcher.
- 2026-12-10: Launch order is enforced by the launcher. Prepare runs first, its manifest
  digests are then recorded in code, and every later phase refuses to submit without them.
  The full run additionally needs `selection.json` naming the reviewed configuration.
- 2026-12-10: Dropped the per-prompt deduplication from the corpus selection; a prompt
  group now only fixes the split. Moved the family to a fresh artifact root.
- 2026-12-10: Reserve conversations follow the split of their prompt group, so a top-up
  can no longer put an answer to a held-out prompt into training. The corpus built without
  this rule is discarded and the family moves to another fresh root.
