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

Pending.

# Conclusions

Pending.

# Changelog

- 2026-12-22: Added the chat renderer with its six tests, the smoltalk corpus family, the SFT
  family for both arms and the evaluation family; registered `xl-chat-data`, `xl-chat-train`
  and `xl-chat-eval`. No job launched.
