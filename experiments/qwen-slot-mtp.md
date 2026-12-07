# Hypothesis

Multi-token prediction heads over the slot projections should speed up speculative
decoding with the trained `q_sps` and `qkv_sps` arms while retaining their
next-token quality. Reusing the vLLM SPS-MTP staged recipe (embedding-only stage
followed by a full unfreeze) should hold the trained slot projections fixed long
enough to fit the new horizon embeddings, mirroring the frozen-parent guarantee
of the slot family.

# Setup

Training function: `workloads.adaptation.qwen_slot_mtp.train`.

# Results

None yet.

# Conclusions

None yet.

# Changelog

- 2026-12-07: Added the MTP tuning family over both trained slot projection arms.
