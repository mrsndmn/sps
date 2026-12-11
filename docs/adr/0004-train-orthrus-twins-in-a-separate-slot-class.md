---
status: accepted
date: 2026-12-12
---

# Train the Orthrus twin set in a separate anchored slot class

The anchored slot family trains a copy of the query, key and value projection of
each layer beside the horizon embeddings. Orthrus also trains a copy of the
output projection and of the query and key norms, and its published drafts are
accepted about twice as often as ours on the same backbone. Keep the current
class unchanged for its four finished cells and add a second class,
`TwinnedSlots`. The second class sends the real rows through the frozen weights
and the slot rows through diffusion twins of `q_proj`, `k_proj`, `v_proj`,
`o_proj`, `q_norm` and `k_norm`. Each twin starts as a copy of its frozen weight.
The horizon embeddings stay trainable, so the trainable set includes the Orthrus
set.

The alternative was a flag inside the existing class. It was not taken: the four
finished cells and their checkpoints must stay reproducible from one unchanged
class, and a flag would put the new routing on their path. The block input of
Orthrus (the anchor token and a mask token, no trainable embeddings) was not
taken; the user kept the learned embeddings on 2026-12-12.

Consequences: the export of a `qkvon` cell carries an output projection and two
norm weights per layer and declares its trainable set in the config. The serving
class reads that key and sends the draft rows through the twins; an export that
lacks a twin tensor fails to load. A `qkvon` cell is a superset of the Orthrus
trainable set, so a gap to Orthrus that remains is not explained by the block
input. The trainable count grows by half, from about 235M to 352M parameters on
Qwen3-1.7B; a probe must confirm memory before a full run.

Basis: the user's answers in the deep interview of 2026-12-11 and 2026-12-12
(scope and block input). The Orthrus trainable set is `DIFF_PARAM_SUFFIXES` in
`src/models/modeling_orthrus_qwen3_5.py` of
https://github.com/chiennv2000/orthrus at commit `4dceab6`, and the 168 diffusion
tensors of `chiennv/Orthrus-Qwen3-1.7B`. Our gap to it is recorded in
`experiments/qwen-slot-orthrus.md`.

The from-scratch drafter of the `sps-xl-anchors` family follows the same rule.
`TwinnedDraft` adds a copy of the output projection of every block beside `Draft`;
these models have no attention norms. The user asked for this ablation on
2026-12-12.
