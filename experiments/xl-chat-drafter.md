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

# Conclusions

On chat traces free of loops, the SPS drafter leads its own arm by 0.041 agreement, 0.27
independent and 0.37 empirical tokens per round and a lower KL, ahead at every horizon with the
margin widest in the middle of the draft; on real text the two are within 0.006 agreement. The
chat drafters take 4.8 to 5.2 tokens per round where the base-model drafters on looping traces
took about 8 and on real text about 2.3. One seed and 18 to 20 held-out rows per arm leave the
on-policy margin at a few standard errors; a 512-prompt evaluation of both drafters is the next
check before any claim.

# Changelog

- 2026-12-22: Added the family: 150k fresh smoltalk prompts (unused by the SFT corpus, one per
  group, decontaminated against the loop prompts), eight single-GPU trace shards per arm under
  the chat template, packing with the model's own answers masked, and the h8 `qkvon` drafter
  (1500 steps, batch 64) on 4 GPUs per arm.
- 2026-12-23: Recorded the traces, both drafter runs and their held-out comparison.
