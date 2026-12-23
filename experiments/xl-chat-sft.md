# Hypothesis

Instruction tuning on chat data under one shared ChatML template makes greedy decoding of the
from-scratch causal and zero-window SPS XL models loop far less, equally in both arms, while the
held-out assistant NLL under the template falls below that of the base models.

# Setup

Data preparation: `workloads.data.xl_chat_corpus.prepare` (`XlChatData.experiment_configs()`).

Training function: `workloads.adaptation.xl_chat_train.train`, launched by the `probe` and
`train` phases of `XlChatTrain.experiment_configs()` for the `ar` and `sps` arms.

Evaluation: `workloads.evaluation.xl_chat_eval.export`, `.generate` and `.loops`
(`XlChatEval.experiment_configs()`).

Chat template: `data.chat_template` (ADR 0005).

# Results

The corpus holds 150,000 train conversations (80,940 packed rows, 94.3M supervised tokens),
177 validation rows, 512 held-out chat prompts and 497 out-of-distribution prompts; 62,686 of
the 1,043,917 smoltalk conversations were too long, 256 malformed, 26,578 dropped by the
8-gram filter. A local re-run reproduced the manifest byte for byte.

Both SFT runs finished the same 5,058 steps (two epochs) from the pretraining checkpoints.
Median step time was 1.65 s (AR) and 3.02 s (SPS) on 4 GPUs, peak memory 51.4 and 65.5 GiB.
Validation NLL on the held-out assistant tokens fell from 1.705 to 1.056 (AR) and from 1.700 to
1.023 (SPS), flattening from about step 4,000 in both arms.

The AR chat model was generated greedily on the 512 held-out chat prompts (up to 1,024
tokens): 9.4% of the completions end in an exact loop, 87.9% stop on `<|im_end|>`, 12.1%
reach the cap; on the 497 out-of-distribution prompts 17.7% loop, 78.3% stop and 21.7% reach the
cap. The remaining failures are long math and code derivations that turn into enumerations.
The base-model comparison and the SPS evaluation were dropped by decision on 2026-12-22.

# Conclusions

The ChatML template and two epochs of smoltalk remove most loops of the AR model: 9.4% against
the 10% target, with the turn-end stop rate 1.1 points under its 90% target. SPS reached the
lower validation NLL, as in pretraining; its loop behaviour was not measured. Residual loops
sit in long derivations, which a longer answer budget or a repetition penalty would address.

# Changelog

- 2026-12-22: Added the chat renderer with its six tests, the smoltalk corpus family, the SFT
  family for both arms and the evaluation family; registered `xl-chat-data`, `xl-chat-train`
  and `xl-chat-eval`. No job launched.
- 2026-12-23: Recorded the corpus, both SFT runs and the AR loop check.
