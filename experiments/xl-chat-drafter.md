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

Pending.

# Conclusions

Pending.

# Changelog

- 2026-12-22: Added the family: 150k fresh smoltalk prompts (unused by the SFT corpus, one per
  group, decontaminated against the loop prompts), eight single-GPU trace shards per arm under
  the chat template, packing with the model's own answers masked, and the h8 `qkvon` drafter
  (1500 steps, batch 64) on 4 GPUs per arm.
