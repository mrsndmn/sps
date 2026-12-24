# Hypothesis

On the instruction-tuned causal and zero-window SPS XL models, anchored `qkvon` drafters trained
on each model's own greedy chat traces reach a higher agreement and more tokens per round than
on the looping base-model traces, and the SPS arm keeps or widens its lead over the causal arm
on non-looping text.

# Setup

Prompt selection: `workloads.data.xl_chat_traces.select_prompts`, trace generation:
`workloads.data.xl_chat_traces.generate`, packing: `workloads.data.xl_chat_traces.pack_traces_job`
(`XlChatDrafter.experiment_configs()`, phases `select`, `trace`, `pack`).

Training function: `workloads.adaptation.sps_xl_onpolicy_train.train`, launched by the `train`
phase of `ChatDraftTrain` for the `ar` and `sps` arms on their `final.pt` SFT checkpoints.

# Results

Both chat models answered the same 150,128 fresh prompts under the chat template. The AR model
produced 51.3M tokens (341 per answer, 88.1% stopped on `<|im_end|>`, 11.9% at the cap), the SPS
model 49.0M tokens (327 per answer, 89.4% and 10.6%). The packed corpora hold 43,628 (AR) and
41,995 (SPS) train rows with 51.2M and 49.0M supervised tokens. Both drafters ran 1,500 steps
(2.2 and 2.3 epochs, 97M pairs each) at 11.2 s and 12.3 s per step on 4 GPUs, with the untrained
first horizon reproducing its model.

Held-out results, on-policy on the model's own chat answers and on the FineWeb-Edu corpus rows:

| Drafter | Test set | KL | Agreement | Tokens/round (indep.) | Tokens/round (empirical) | Perfect-draft |
|---|---|---|---|---|---|---|
| AR | on-policy chat | 1.622 | 0.5657 | 3.53 | 4.79 | 0.207 |
| SPS | on-policy chat | 1.474 | 0.6072 | 3.80 | 5.16 | 0.255 |
| AR | corpus | 3.281 | 0.2505 | 2.27 | 2.39 | 0.000 |
| SPS | corpus | 3.322 | 0.2558 | 2.35 | 2.46 | 0.001 |

Agreement by horizon on the chat test rows, horizons 1 to 8: AR 0.925, 0.751, 0.657, 0.560,
0.469, 0.424, 0.392, 0.337; SPS 0.945, 0.784, 0.695, 0.602, 0.539, 0.478, 0.438, 0.369. The
on-policy validation rows (16 AR, 15 SPS, different rows per arm) end at agreement 0.5205 and
0.5217. The chat models keep the base models' top-1 on corpus text (0.48 against 0.49).

A 512-prompt evaluation on 2026-12-23 (the held-out chat prompts, each chat model's own greedy
answer, 64 anchors per row, about 258k pairs per arm) ties the two drafters:

| Drafter | KL | Agreement | Tokens/round (indep.) | Tokens/round (empirical) | Perfect-draft | Agreement h1 to h8 |
|---|---|---|---|---|---|---|
| AR | 1.608 | 0.5742 | 3.63 | 4.83 | 0.193 | 0.935, 0.774, 0.660, 0.570, 0.491, 0.429, 0.374, 0.330 |
| SPS | 1.598 | 0.5744 | 3.63 | 4.82 | 0.192 | 0.939, 0.772, 0.656, 0.568, 0.492, 0.428, 0.378, 0.332 |

The SPS chat model's answers on these prompts are shorter (median 188 against 212 tokens), loop
in 6.6% against 9.4% of the prompts and stop on `<|im_end|>` in 90.8% against 87.9%.

The h32 drafters (32 horizons, 32 anchors per row, the same traces, 1,500 steps on two nodes of
four GPUs at 5.6 s and 6.2 s per step) end at on-policy validation agreement 0.230 (AR) and 0.236
(SPS) with 4.8 and 5.4 empirical tokens per round. The same 512-prompt evaluation with 16 anchors
and 32 horizons per row gives:

| Drafter | KL | Agreement | Tokens/round (indep.) | Tokens/round (empirical) | Perfect-draft (32 of 32) | Agreement at h1, h2, h4, h8, h16, h32 |
|---|---|---|---|---|---|---|
| AR h8 | 1.608 | 0.5742 | 3.63 | 4.83 | 0.193 | 0.935, 0.774, 0.660, 0.330, —, — |
| SPS h8 | 1.598 | 0.5744 | 3.63 | 4.82 | 0.192 | 0.939, 0.772, 0.656, 0.332, —, — |
| AR h32 | 3.150 | 0.2718 | 3.27 | 5.48 | 0.041 | 0.923, 0.725, 0.466, 0.264, 0.162, 0.159 |
| SPS h32 | 3.190 | 0.2647 | 3.30 | 5.17 | 0.029 | 0.932, 0.723, 0.477, 0.265, 0.164, 0.135 |

On the corpus rows the h32 drafters agree in 0.106 and 0.108 of the pairs (2.2 and 2.3 tokens per
round). The `eval` phase reproduced these AR numbers exactly; on the SPS side it scored 0.5750
agreement and 4.81 empirical tokens per round (h8) and 0.2627 and 5.13 (h32) on the regenerated
SPS answers, which loop in 7.6% instead of 6.6% of the prompts. The CE and horizon-weighted h32
cells are in `experiments/xl-chat-drafter-ce.md`.

# Conclusions

On chat traces free of loops the two drafters are indistinguishable at this budget: the 512-prompt
evaluation gives 0.5742 against 0.5744 agreement and the same tokens per round, so the 0.041
margin of the 20-row held-out set was sampling noise, as the tie on the validation rows already
suggested. The h32 drafters tie as well (0.2718 against 0.2647, 5.5 against 5.2 empirical tokens
per round, the AR excess coming from perfect 32-token drafts inside its more frequent loops). On
real text every pair is within 0.006 agreement. The chat drafters take 4.8 tokens per round where
the base-model drafters on looping traces took about 8 and on real text about 2.3. SPS
pretraining lowers the chat model's own NLL (1.023 against 1.056) and its loop rate, but it does
not make its drafter accept more at 1,500 steps and one seed, at 8 or at 32 horizons.

Going from 8 to 32 horizons at the same pair budget costs the early horizons (agreement at
horizon 8 falls from 0.33 to 0.26) and buys 0.35 to 0.65 empirical tokens per round, with deep
agreement flattening near 0.15; the draft pass of a round grows four times. On chat answers h8
is the better operating point.

# Changelog

- 2026-12-22: Added the family: 150k fresh smoltalk prompts (unused by the SFT corpus, one per
  group, decontaminated against the loop prompts), eight single-GPU trace shards per arm under
  the chat template, packing with the model's own answers masked, and the h8 `qkvon` drafter
  (1500 steps, batch 64) on 4 GPUs per arm.
- 2026-12-23: Recorded the traces, both drafter runs and their held-out comparison.
- 2026-12-23: Recorded the 512-prompt evaluation that ties the two drafters.
- 2026-12-23: Added the h32 variants `ar-qkvon-chat-h32` and `sps-qkvon-chat-h32`: 32 horizons
  with 32 anchors per row on the same chat traces, 1500 steps, two nodes of four GPUs per arm.
- 2026-12-23: Recorded both h32 runs and their 512-prompt evaluation.
- 2026-12-24: Added the `eval` phase (`ChatDraftEval`, one GPU): a trained drafter scored on its
  model's answers to the 512 held-out chat prompts, 64 anchors for eight horizons and 16 for
  thirty-two; replaces the scratch script used for the earlier 512-prompt numbers.
