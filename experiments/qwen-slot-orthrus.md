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

Pending. The corpus preparation and the short runs have not been launched.

# Conclusions

Pending.

# Changelog

- 2026-12-10: Added the anchored slot family — Nemotron v2 chat, math and code preparation
  with assistant masks, the anchored forward with causal and bidirectional masks,
  full-vocabulary KL, slots-only checkpoints and the named launcher.
- 2026-12-10: Launch order is enforced by the launcher. Prepare runs first, its manifest
  digests are then recorded in code, and every later phase refuses to submit without them.
  The full run additionally needs `selection.json` naming the reviewed configuration.
