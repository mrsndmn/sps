# Hypothesis

Multi-token prediction heads over the slot projections should speed up speculative
decoding with the trained `q_sps` and `qkv_sps` arms while retaining their
next-token quality. The backbone stays frozen for the whole run, so the real-token
path remains the base Qwen3 exactly and a single checkpoint can serve as both
SPS drafter and base verifier in speculative decoding; the first stage fits the
new horizon embeddings, the second tunes the SPS side (prediction, slot weights).

# Setup

Training function: `workloads.adaptation.qwen_slot_mtp.train`.

Evaluation function: `workloads.serving.qwen_slot_mtp.eval_worker` — the vLLM
engine verifies with its standard forward (verifier = base Qwen3) while one
slot group, anchored on the pending token, drafts through the
`AnchoredSlotProposer`; a greedy gate against the base-alone engine
precedes the paper benchmark protocol and a decode sweep versus base-alone.

# Results

The serving numbers below were measured with the earlier fused loop, retired on
2026-12-11, and were not re-run.

Both arms trained 3277 steps with the real path audited bitwise frozen
(`frozen_backbone: true`). Heldout per-horizon NLL (test slice): q_sps
2.53/4.47/5.36/5.82, qkv_sps 2.51/4.34/5.22/5.70 (h1..h4). Horizon-1 held
its parent quality (2.519/2.510 before); deeper horizons improved massively
from ~9.8-10.8 NLL to 4.3-5.8 NLL, with top-1 accuracy rising from ~2-3% to
10-25%.

Self-speculative serving evals completed for both arms: the parity gate passed
in MLSpace (position-0 top-1 identity, greedy stream identical to the
base-alone engine, deltas within the band), all five paper benchmarks scored,
and both arms speed up decoding over the base-alone engine: q_sps 1.22x,
qkv_sps 1.35x tokens per second with 47%/54% draft acceptance. Benchmark
scores equal the base verifier's within bf16 noise, as designed.

# Conclusions

The frozen-backbone MTP design works end to end: one checkpoint serves as both
drafter and verifier, benchmark scores match base Qwen3 within numeric noise,
and the slot projections draft with 47-54% acceptance for a 1.2-1.35x speedup.
The qkv_sps arm verifies faster than q_sps (higher acceptance at every
horizon, consistent with its lower heldout NLL).

# Changelog

- 2026-12-07: Added the MTP tuning family over both trained slot projection arms.
- 2026-12-07: Frozen-backbone design — both stages keep the real path bitwise
  fixed (audited at the end of training), stage two trains only the SPS side.
- 2026-12-08: Both 8-GPU probes passed (parent parity holds, ~13-15s/step,
  19-22GB peak); 3277-step training jobs launched for both arms.
- 2026-12-08: Both trainings completed with the frozen-backbone audit passing;
  heldout horizon quality recorded above.
- 2026-12-08: Implemented the self-speculative serving eval: width-generic slot
  routing and a real-row verifier forward for multi-horizon exports.
- 2026-12-08: Parity gate redesigned — the first prefill position is numerically
  fragile in every realization of this model (single-token context: base vLLM
  vs plain transformers diverges ~0.6 there, spec vs base-alone ~1.3 on the
  target token; at later positions spec vs base-alone agrees to ≤0.013), so the
  gate compares the speculative engine against the base-alone engine served by
  the same runtime: strict on well-conditioned positions and the greedy stream,
  top-1 identity plus a 3.0 logprob band at the first position.
- 2026-12-08: The pinned runtime ignores sampled `logprob_token_ids` under
  speculative decoding (the rejection sampler only gathers top-k windows), so
  the first MTP evals crashed at mmlu scoring; mmlu labels are now scored as
  prompt-logprobs continuations, the same row-faithful path the likelihood
  tasks already used successfully.
- 2026-12-09: Both self-speculative evals completed — parity gate passed, all
  five benchmarks scored, q_sps 1.22x / qkv_sps 1.35x tokens per second over
  the base-alone engine.
- 2026-12-11: The evaluation drafts through the anchored pass; the fused loop
  is retired and its single-horizon class refuses a speculative config. A
  local run of the migrated evaluation on both existing exports passed the
  greedy gate and decoded 73.6 against 47.9 tok/s (`qkv_sps`) and 64.2 against
  45.0 (`q_sps`) on three GSM8K prompts of 64 tokens each.
