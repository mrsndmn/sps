# Hypothesis

Speculative drafting on the post-trained Qwen3-1.7B can be compared across methods on
the tasks the Orthrus paper uses. Every drafting arm must reproduce the greedy stream of
the plain model while decoding faster, and its acceptance should match what training
measured.

# Setup

Data preparation: `workloads.evaluation.spec_bench.prepare`.

Orthrus weights: `workloads.evaluation.spec_bench.orthrus_export`.

Evaluation function: `workloads.evaluation.spec_bench.evaluate`.

# Results

Baselines are complete on every task: plain decoding, EAGLE-3 at 3 and 8 drafts, Orthrus
at 8 and 31 drafts. One A100, single request, greedy, commit `7965518`. HumanEval and
MBPP are not scored yet; their trajectories are stored for the sandboxed step.

Decode speed in tokens per second, with the ratio to plain decoding in brackets:

| Arm | GSM8K | MATH-500 | HumanEval | MBPP |
|---|---|---|---|---|
| plain | 45.3 | 45.2 | 45.9 | 46.5 |
| eagle3-3 | 88.8 [1.96] | 89.7 [1.98] | 92.7 [2.02] | 74.6 [1.60] |
| eagle3-8 | 88.2 [1.95] | 92.8 [2.05] | 96.8 [2.11] | 72.6 [1.56] |
| orthrus-8 | 155.3 [3.43] | 182.5 [4.04] | 173.1 [3.77] | 130.8 [2.81] |
| orthrus-31 | 198.1 [4.37] | 253.6 [5.61] | 222.5 [4.85] | 147.4 [3.17] |

Tokens per verify round, bonus token included:

| Arm | GSM8K | MATH-500 | HumanEval | MBPP |
|---|---|---|---|---|
| eagle3-3 | 2.44 | 2.48 | 2.56 | 2.11 |
| eagle3-8 | 2.76 | 2.79 | 2.96 | 2.24 |
| orthrus-8 | 5.75 | 6.43 | 6.34 | 4.98 |
| orthrus-31 | 7.28 | 9.26 | 8.33 | 5.53 |

Accuracy by string comparison, non-thinking, with this benchmark's instruction:

| Arm | GSM8K (1319) | MATH-500 (500) |
|---|---|---|
| plain | 0.324 | 0.650 |
| eagle3-3 | 0.318 | 0.638 |
| eagle3-8 | 0.321 | 0.652 |
| orthrus-8 | 0.321 | 0.652 |
| orthrus-31 | 0.334 | 0.646 |

The two-epoch `distinct_causal` export, served by the fused loop, since retired, as its whole
trained group at thirty-one drafts (commit `19d2833`, one A100, single request, greedy):

| Task | tok/s | Ratio to plain | Tokens per round | ms per round | Accepted drafts per round |
|---|---|---|---|---|---|
| GSM8K | 53.9 | 1.19 | 3.48 | 64.5 | 2.48 |
| MATH-500 | 48.2 | 1.07 | 4.23 | 87.8 | 3.23 |
| HumanEval | 65.7 | 1.43 | 4.68 | 71.3 | 3.71 |
| MBPP | 55.0 | 1.18 | 3.26 | 59.3 | 2.31 |

Decode took 103 minutes on GSM8K and 128 on MATH-500, against 28.5 and 25.0 for
`orthrus-31`. String accuracy is 411 of 1319 (0.312) on GSM8K and 322 of 500 (0.644) on
MATH-500, against 0.324 and 0.650 for plain decoding and 0.318–0.334 and 0.638–0.652 for
the baselines; the GSM8K gap to plain decoding is about one standard error of the
difference. The conditional acceptance of the first draft is 0.67–0.75, where
`orthrus-31` has 0.92–0.95, and it stays near 0.7 at every later position, so a long tail
of drafts is rarely reached. `orthrus-31` needs 37 ms per round.

# Conclusions

Orthrus is the baseline to beat on this model: 3.2–5.6 times plain decoding with 5.5–9.3
tokens per round. EAGLE-3 stays near twice plain decoding with 2.1–3.0 tokens per round,
and its eighth draft adds acceptance but no throughput. Accuracy is the same across arms
within the spread of near-tie numerics, so no arm loses answers; `eagle3-8` and
`orthrus-8` even stored streams of equal length on all four tasks. The anchored
on-policy slot export reaches 3.0–4.5 times plain decoding and 5.2–7.6 tokens per round:
the anchored loop and on-policy training close most of the fused-loop gap, while the
first-draft acceptance is at or above Orthrus and the later drafts decay faster,
leaving it 0.7–1.7 tokens per round behind `orthrus-31`.

`orthrus-8` computes the full 32-row block, so its speed is not that of a block trained
at eight.

As served, the old fused slot draft is 1.1–1.4 times plain decoding. Two independent
losses add up: a round accepts 2.3–3.7 drafts where `orthrus-31` accepts 4.5–8.3, and a
round costs 59–88 ms against its 37. Both come from the serving path rather than from the
trained weights. The proposer takes its drafts from the slot group of the token before the
pending one, so every draft is predicted without the newest token, and the forward
computes slot rows for every input token, 1,056 rows per round of which one group is
used. The other three configurations have not been served.

The full equal-compute on-policy `distinct_causal` export, served by the anchored
two-pass loop at thirty-one drafts (`slot-anchored-onpolicy-31`, commit `f8fc015`; GSM8K
and MATH-500 were run as four row shards each and merged, HumanEval and MBPP as single
jobs; one A100, single request, greedy):

| Task | tok/s | Ratio to plain | Tokens per round | Accepted drafts per round | Draft acceptance rate | Accuracy |
|---|---|---|---|---|---|---|
| GSM8K | 147.4 | 3.26 | 5.54 | 4.56 | 0.147 | 0.3336 |
| MATH-500 | 203.8 | 4.51 | 7.62 | 6.64 | 0.214 | 0.6460 |
| HumanEval | 189.6 | 4.13 | 7.19 | 6.20 | 0.200 | — |
| MBPP | 137.1 | 2.95 | 5.21 | 4.23 | 0.136 | — |

Conditional acceptance starts at 0.950, 0.954, 0.962 and 0.951 on the four tasks (above
`orthrus-31`'s 0.920–0.949) and falls to 0.806, 0.854, 0.886 and 0.827 at the second
draft (below its 0.835–0.899). Accuracy matches plain and Orthrus within string
scoring: GSM8K 440/1319 (0.3336, same as `orthrus-31`, plain 0.3237); MATH-500 323/500
(0.646, same as `orthrus-31`, plain 0.650). `capped_rate` is 0.0045, 0.108, 0.0 and
0.002.

The 300-step short on-policy export, served identically (`slot-anchored-onpolicy-short-31`,
commit `c743ec5`; same four-row shard setup on long tasks):

| Task | tok/s | Ratio to plain | Tokens per round | Accepted drafts per round | Cond. acceptance draft 1 → 2 | Accuracy |
|---|---|---|---|---|---|---|
| GSM8K | 99.4 | 2.20 | 3.75 | 2.75 | 0.954 → 0.760 | 0.3336 |
| MATH-500 | 109.6 | 2.43 | 4.23 | 3.24 | 0.962 → 0.797 | 0.6460 |
| HumanEval | 103.4 | 2.25 | 4.02 | 3.03 | 0.972 → 0.828 | — |
| MBPP | 86.5 | 1.86 | 3.42 | 2.40 | 0.949 → 0.740 | — |

The short budget keeps the first draft acceptance near the full model (0.949–0.972)
but leaves the later drafts much weaker: 3.4–4.2 tokens per round against 5.2–7.6,
so 1.9–2.4 times plain decoding against 3.0–4.5. The full budget moves every task
up (GSM8K 5.54, MATH-500 7.62, HumanEval 7.19, MBPP 5.21 tokens per round). Accuracy
is unchanged (0.3336 and 0.6460).

# Changelog

- 2026-12-10: Added the instruct speculative decoding benchmark — four generation tasks
  shared with the Orthrus paper, one single-request job per arm and task, greedy
  trajectories with decode time and speculative counters. Scoring that needs code
  execution is left to a later sandboxed step.
- 2026-12-10: Added the Orthrus baseline as its own greedy loop: the trained block runs
  its diffusion pass in the proposer and the frozen backbone verifies with its standard
  path. The export audits every frozen tensor against the backbone snapshot. In a local
  two-row check the served drafts agreed with an independent pure-torch reference on
  28/31 and 30/31 positions, each difference at a near-tie. Drafted streams left the
  plain bf16 stream only where the float32 margin was at most 0.45 nat, and the plain
  bf16 stream itself left float32 greedy decoding at a 0.08-nat tie.
- 2026-12-10: Review fixes. The registry's inspection subprocess now finds the serving
  classes, the runtime pin is checked only when submitting, a retry of a finished table
  reports the stored measurements without building an engine, a torn last line is cut
  off, and the worker digest joined the resume identity.
- 2026-12-10: Recorded before any slot job: the slot exports compute all 32 slot rows
  per step whatever the offered draft count, and `orthrus-8` runs the full 32-row block,
  so those arms measure acceptance at eight drafts, not the speed of a block trained at
  eight.
- 2026-12-10: Each slot export is served at eight and at thirty-one drafts, the whole
  trained group; narrower exports are an open question until the full runs finish.
- 2026-12-10: Baselines complete on all four tasks; an independent review of the
  serving commit returned APPROVE.
- 2026-12-11: Dropped the eight-draft slot arms. An export computes all its slot rows at every step whatever the offered draft count, so each configuration is served only as its whole trained group, at thirty-one drafts.
- 2026-12-11: Recorded the `distinct_causal` export at thirty-one drafts on all four tasks; an independent review of the commit that dropped the eight-draft slot method returned APPROVE.
- 2026-12-11: Added the anchored slot arms, `slot-anchored-<config>-8` and `-31` for the
  causal configurations and `-31` for the bidirectional ones. The backbone verifies with its
  standard forward and one slot group, anchored on
  the pending token, drafts in its own pass, so the first draft is slot 1 and reads the
  anchor; a causal group is cut at its last read slot, a bidirectional one keeps every slot
  and redoes its anchor row with a second kernel call. Local checks on the full
  `distinct_causal` export before any launch, through the pinned runtime:
  - The pass's kernel calls reproduce the training mask to 7e-7 in fp32, for both masks and
    for the cut causal group; without the anchor's second call the bidirectional anchor row
    is off by 0.11 to 2.46.
  - Against the training-side anchored forward on the same weights, over 48 prompts and
    horizons 1–8, the drafts agree on every one of the 252 pairs where the reference's top-two
    margin is at least 0.5 nat. All nine disagreements lie at margins of at most 0.25 nat;
    mean KL 0.002, largest 0.019.
  - On 31 Nemotron test rows used as prompts (1,024 tokens, 256 greedy tokens each): with
    eight drafts the first draft is accepted in 92.6% of 1,708 rounds against 94.1% in
    training, with 3.68 tokens per round; the fused loop at eight drafts gives 55.2% and
    2.49. With thirty-one drafts: 92.0% and 3.78. Unconditional agreement of the drafts with
    the committed stream falls from 0.926 at the first horizon to 0.655, 0.490, 0.395 and
    0.300 at the next four.
  - Decode on the same rows, one A100: plain 44.3 tok/s, anchored 96.0 at eight drafts and
    99.7 at thirty-one (2.2x plain), fused 22.4 at eight drafts. The fused pass reads the
    cache once per slot row and query head, so its cost grows with the prompt length; at
    these 1,024-token prompts it is slower than plain decoding.
  - The greedy stream equals the plain stream on 13 of 31 prompts for either anchored arm
    (10 for the fused arm at eight drafts); every first divergence is a near-tie of the plain
    model, its top-two margin at most 0.25 nat in bf16.
- 2026-12-11: Retired the fused slot arms and the method behind them. Their names are
  unknown to the native CLI and to the named launcher, and a test keeps the fork's fused
  proposer out of everything a job can launch, apart from the older families that run in
  their own runtime. The published `slot-distinct_causal-31` results above stay as the
  record of that loop. The staged copy of an export now remembers which export it serves
  and is rebuilt when another one is staged into the same place.
- 2026-12-15: Added the `slot-anchored-onpolicy-31` arm serving the on-policy
  `distinct_causal` export, and row sharding for long tasks: GSM8K and MATH-500 run as
  four single-GPU shard jobs whose trajectories are merged into the usual full summary;
  HumanEval and MBPP remain single jobs.
- 2026-12-15: Recorded the `slot-anchored-onpolicy-31` benchmark on all four tasks and
  its comparison with `orthrus-31` and plain decoding.
- 2026-12-16: Added `slot-anchored-onpolicy-short-31`, serving the short on-policy
  checkpoint with the same four shards on long tasks.
- 2026-12-16: Recorded the short on-policy benchmark on all four tasks beside the full
  on-policy run.
