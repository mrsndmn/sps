---
status: accepted
date: 2026-12-22
---

# Use a two-token ChatML template on reserved vocabulary ids for the from-scratch models

The from-scratch `standard` and `sps` XL models have a fixed GPT-2 vocabulary of 50304 ids and
are tokenized with the `gpt2` encoding of `tiktoken`. Id 50257 is the SPS predict token, 50303 is
padding and 50256 is `<|endoftext|>`. The models need one chat format for instruction tuning,
generation and later drafter traces. The format must not change the vocabulary, because an
embedding resize breaks the pretrained checkpoints and the SPS predict token.

Use a ChatML-style template with two special tokens: `<|im_start|>` = 50258 and `<|im_end|>` =
50259. Roles are plain text. An assistant turn renders as `<|im_start|>assistant\n`, the content
and `<|im_end|>`. A generation prompt ends with `<|im_start|>assistant\n`. Generation stops on
`<|im_end|>`; `<|endoftext|>` is also a stop id. Inside packed training rows, `<|endoftext|>`
separates conversations, so the document masking of pretraining stays active. The id 50257
never appears in text.

The template is a renderer over `tiktoken`: text segments are encoded with `enc.encode` and the
special ids are inserted directly. The renderer lives in `src/data/chat_template.py` and serves
the data, training and evaluation families.

The alternatives were not taken. Four Zephyr-style role tokens add more new embeddings to learn.
Plain-text markers without new tokens give a weak turn boundary. An HF tokenizer with a Jinja
template adds a second tokenizer to a project that has none for these models.

Consequences: every consumer of the from-scratch chat models uses ids 50258 and 50259 and the
stop set {50259, 50256}. The two embeddings start untrained and learn during instruction tuning.
A change of the template requires new instruction-tuned checkpoints. The loop rate and the
turn-end stop rate are defined on this template.

Basis: the user's answers in the deep interview of 2026-12-22
(`run/deep-interview/deep-interview-xl-chat-sft.md`, rounds 5 and 9). Vocabulary facts:
`ModelArgs` in `src/experiments/worker_args.py`. Tokenizer use: `src/data/prepare.py`.
