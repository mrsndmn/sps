# SPS Experiments

## Prediction slots and attention

**Zero-window SPS** — An SPS variant in which each prediction slot can attend only to itself and to causally visible input tokens.

**SPS MTP group** — An ordered set of prediction slots that share one visible text prefix and predict consecutive future tokens. Each slot can attend only to that prefix, itself and earlier slots in the same group.

**Prediction horizon** — The distance in tokens from the last visible text token of an SPS MTP group to the token that a slot predicts. The next token has a prediction horizon of one.

## Model adaptation and quality

**AR-to-SPS adaptation** — Conversion of a pretrained autoregressive (AR) language model to zero-window SPS. The adapted model uses dedicated prediction slots for next-token predictions, and the original AR model provides the quality reference.

**Observed quality retention** — A pilot outcome in which every selected benchmark point estimate for the adapted model matches or exceeds the original model’s estimate, and held-out negative log-likelihood stays the same or decreases. These comparisons use matched evaluations and describe only the observed results.

**Pilot comparison** — A shortened experiment that trains SPS and a standard Transformer on the same data with the same training-token budget. It tests the direction of an effect reported in the paper.

## Speculative decoding and verification

**SPS verifier** — The next-token distribution from the first prediction slot of an SPS model at a given prefix. It serves as the reference for accepting or correcting proposed tokens.

**SPS speculative decoding** — A generation method that checks multi-token prediction (MTP) proposals against the SPS verifier. Its acceptance and correction rule preserves the verifier’s output distribution.

**Shared-backbone SPS-MTP** — An SPS model that uses the same backbone weights to propose tokens at multiple prediction horizons and to verify them with the first prediction slot. Ordinary decoding uses the same model with only the first slot.

## Anchored slot drafting

**Anchored group** — The slot rows that one anchor position drafts, one row per prediction horizon. The real rows come first in the forward, then the groups.

**Diffusion twin** — A trainable copy of one frozen attention weight of a layer. Only the slot rows pass through it.

**Routed module** — A module that sends the real rows through the frozen backbone weight and the slot rows through its diffusion twin.

**Trainable set** — The parameters that receive gradients in one run. The cell name of the anchored slot family selects it: `qkv` trains the query, key and value twins, `qkvon` also the output projection and the query and key norms.

## Decoding controls and performance

**AR Qwen control** — The original instruction-tuned autoregressive Qwen model that serves as the quality reference and verifies proposals in the EAGLE-3 control.

**EAGLE-3 control** — Speculative decoding that pairs a compatible EAGLE-3 proposer with the AR Qwen control. Its speed baseline is ordinary decoding with the AR Qwen control.

**Matched-verifier speedup** — The ratio of ordinary decoding time to speculative decoding time for the same verifier on a matched workload. Each verifier has its own baseline, and results include absolute latency, throughput and quality.

## Experiment definitions

**Named experiment** — A run or collective operation selected by an exact `FAMILY/NAME` key. A family defines its available phases. A phase can take options such as a checkpoint step or an evaluation workload.

## Instruction tuning and loops

**XL chat template** — The ChatML-style chat format of the from-scratch models with two special tokens: `<|im_start|>` (50258) and `<|im_end|>` (50259). Roles are plain text. Generation stops on `<|im_end|>`.

**Chat renderer** — The module that turns a message list into token ids and an assistant mask under the XL chat template. It encodes text segments with the `gpt2` encoding of `tiktoken` and inserts the special ids directly.

**Chat corpus** — The prepared instruction-tuning data of the from-scratch models: smoltalk conversations under the XL chat template, at most 2048 tokens, split by group hash into train conversations and held-out prompts.

**Loop rate** — The share of greedy completions whose suffix repeats one period at least three times over at least 24 tokens. The detector measures an exact periodic suffix.

**Turn-end stop rate** — The share of greedy completions that end on `<|im_end|>` before the token limit. A completion that ends on `<|endoftext|>` is counted separately.
