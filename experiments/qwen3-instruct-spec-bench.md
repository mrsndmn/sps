# Hypothesis

Speculative drafting on the post-trained Qwen3-1.7B can be compared across methods on
the tasks the Orthrus paper uses. Every drafting arm must reproduce the greedy stream of
the plain model while decoding faster, and its acceptance should match what training
measured.

# Setup

Data preparation: `workloads.evaluation.spec_bench.prepare`.

Evaluation function: `workloads.evaluation.spec_bench.evaluate`.

# Results

Pending. The benchmark tables and the baseline jobs have not been launched.

# Conclusions

Pending.

# Changelog

- 2026-12-10: Added the instruct speculative decoding benchmark — four generation tasks
  shared with the Orthrus paper, one single-request job per arm and task, greedy
  trajectories with decode time and speculative counters. Scoring that needs code
  execution is left to a later sandboxed step.
