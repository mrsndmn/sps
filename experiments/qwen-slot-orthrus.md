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
math; 65.5% of its tokens are assistant output. About 5% of the rows carry no assistant
token at all.

All three short runs finished with the real path audited as frozen, at 20.3–20.6 s per
8-GPU step. They share the data order and the sampled anchors, so their held-out scores pair
one to one. On 32 held-out test rows (254,176 anchor-horizon pairs):

| Configuration | Held-out KL | Greedy agreement with teacher | Tokens per verify round |
|---------------|-------------|-------------------------------|-------------------------|
| distinct_causal | 4.028 | 0.169 | 2.95 |
| shared_causal | 4.033 | 0.168 | 2.94 |
| shared_bidirectional | 4.034 | 0.168 | 2.93 |

Tokens per verify round is the expected number the base model would commit, one plus the
sum of the products of the per-horizon agreements; it stops growing beyond four drafts.

A probe on 8 instances of 4 GPUs runs one step in 5.26 s against 20.7 s on a single
8-GPU node, 3.92 times faster, with the same sanity deviations and 43.4 GiB peak per GPU.
Each step is logged once, so the global batch is sharded over all 32 ranks. The full run
projects to about 11 hours there against about 44 on one node.

Validation KL fell from 4.27–4.33 at step 50 to 3.92–3.93 at step 300 while agreement rose
from 0.14 to 0.175; the curves flatten after step 200 under the short cosine schedule. For
`distinct_causal` the agreement by horizon is 0.937 at 1, 0.647 at 2, 0.458 at 3, 0.336 at
4, 0.154 at 8, 0.093 at 16 and 0.073 at 32, and the other two configurations stay within
0.006 of it at every horizon. KL against the teacher grows from 0.06 nats at horizon 1 to
4.84 at horizon 32.

The two-epoch run of `distinct_causal` on 4 instances of 4 GPUs finished at 10.4 s per
step. On the same 32 held-out test rows it reaches KL 3.497 and agreement 0.248, against
4.028 and 0.169 after 300 steps. Validation KL fell from 3.677 at step 1000 to 3.392 at the
end and is flat over the last thousand steps. Agreement by horizon is 0.941, 0.727, 0.604
and 0.515 at horizons 1–4, 0.305 at 8, 0.166 at 16 and 0.096 at 32, so a round yields 3.40
tokens from eight drafts and no more from thirty-two.

The two-epoch runs of `shared_causal`, `shared_bidirectional` and
`distinct_bidirectional` finished on the same nodes at the same step time. On the same
test rows all four cells of the embedding-by-mask table pair one to one:

| Configuration | Held-out KL | Greedy agreement with teacher | Tokens per verify round |
|---------------|-------------|-------------------------------|-------------------------|
| distinct_causal | 3.497 | 0.248 | 3.40 |
| shared_causal | 3.506 | 0.247 | 3.39 |
| shared_bidirectional | 3.489 | 0.248 | 3.39 |
| distinct_bidirectional | 3.470 | 0.250 | 3.40 |

The four differ by at most 0.010 in agreement at any horizon, by at most 0.018 nats on
the validation curves and by 0.036 nats in held-out KL. Both bidirectional cells sit
below both causal cells and both per-horizon cells below both shared cells, by 0.011–0.027
nats each; the held-out KL fell from 3.665 at step 1000 to 3.384 at the end for
`distinct_bidirectional`, the lowest of the four at every checkpoint.

Tokens per verify round above counts the first draft as slot 1 of a group anchored on the
pending token. The fused serving loop, retired on 2026-12-11, could not use that slot: it
reused slots 2..k+1 of the
group before the pending token, so its first draft is a horizon-2 prediction. From the same
agreements, that loop was to commit 2.08 tokens per round after 300 steps and 2.55 after two
epochs, against 2.95 and 3.40 for the anchored loop. The anchored count is what the two-pass
serving in `experiments/qwen3-instruct-spec-bench.md` realizes.

Measured the same day in serving, on 31 test rows used as prompts with 256 greedy tokens each
and eight drafts: the anchored loop accepts its first draft in 92.6% of 1,708 rounds, against
94.1% here, and commits 3.68 tokens per round; the fused loop accepts in 55.2% and commits
2.49. The fused number sits below its 2.55 estimate because every fused round starts from the
token before one the verifier just overruled, and drafts agree far less from such contexts:
the second horizon in 47% of those rounds against 67% after accepted drafts.

# Conclusions

The embedding parameterisation and the mask do not separate the configurations at the
short budget: held-out KL differs by 0.006 and agreement by 0.001. Two epochs leave the
four cells within KL 3.470–3.506 and agreement 0.247–0.250. The bidirectional mask is
ahead of the causal one by 0.01–0.03 nats and a per-horizon embedding ahead of a shared one
by the same amount, consistently in direction, but the gain is a few thousandths of a
token per round. The per-horizon embedding with the causal mask, the original design,
stays the default.

Greedy drafts already match the teacher at the first position in 94% of cases. The full
budget moves the held-out yield from 2.95 to 3.40 tokens per verify round: the third and
fourth drafts become worth drafting while rows beyond the eighth barely move. Both numbers
are in-domain held-out estimates on corpus rows, not task-level speedups, and they stay
well short of the 8.4 tokens per round Orthrus reports for its 1.7B model on other prompts.
The comparison that counts is tokens per forward pass on GSM8K, MATH-500, HumanEval and
MBPP in the serving path.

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
- 2026-12-10: Recorded the three 300-step short runs and the held-out comparison.
- 2026-12-10: The full run validates and checkpoints every 1000 steps and is gated on a
  probe repeated into a fresh output on the current code.
- 2026-12-10: Added multi-node training. A phase carries its node count; across nodes
  MLSpace starts one process per GPU and the publication wrapper supplies the rendezvous.
  The probe and the full run move to 8 instances of 4 GPUs.
- 2026-12-10: The global rank shards the batch and gates rank-zero work; the local rank
  only selects the device. The full run moves to 4 instances of 4 GPUs after a 32-GPU
  submission waited in the queue without starting.
- 2026-12-10: `selection.json` lists every configuration allowed a full run, and one
  multi-node probe of the current code opens the gate for the whole family. All three
  configurations are queued on 4 instances of 4 GPUs.
- 2026-12-10: Added the fourth cell of the embedding-by-mask table,
  `distinct_bidirectional`, with one embedding per horizon under the bidirectional mask.
  A full run no longer requires its own short run; the reviewed selection is the gate.
  The new configuration is queued for its full run without a probe or a short run.
- 2026-12-10: Added serving support for the bidirectional exports. The pinned vLLM runtime
  takes a kernel flag that lets the slot rows of a group read one another, and the slot
  serving class passes it from the export's `slot_mask`.
- 2026-12-11: Recorded the two-epoch run of `distinct_causal`.
- 2026-12-11: The held-out and validation reports record `round_tokens` for both serving
  loops, computed from the per-horizon agreements. The count reported before described only
  the loop anchored on the pending token; the fused loop reads one horizon further.
- 2026-12-11: Retired the fused serving loop. The exports are served speculatively only by
  the anchored pass, and the single-horizon serving class refuses a speculative config.
- 2026-12-12: Added `TwinnedSlots` and the four `qkvon_` cells. Beside the horizon
  embeddings they train the set Orthrus does: a copy of the output projection and of the
  query and key norms joins the q, k, v copies of each layer. The block input, loss and
  schedule stay those of the family and the exports are served by the anchored pass. The
  decision is recorded in `docs/adr/0004`. No run launched.
- 2026-12-12: Checked the anchored pass on a twinned export in the pinned runtime. The export
  was untrained with its twins within five percent of the frozen weights. Against the
  training forward on 24 corpus rows used as prompts, none of the 162 pairs with a reference
  margin of 0.5 nat or more disagreed, at a mean KL of 0.002; a reference on the frozen
  weights instead of the twins disagreed on 23 of 180 such pairs.
- 2026-12-12: Recorded the two-epoch run of `shared_causal` beside `distinct_causal`.
- 2026-12-13: Recorded the two-epoch run of `shared_bidirectional`.
- 2026-12-13: Recorded the two-epoch run of `distinct_bidirectional`; all four cells of the embedding-by-mask table are in.
