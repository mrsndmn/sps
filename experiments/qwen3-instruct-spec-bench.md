# Hypothesis

Speculative drafting on the post-trained Qwen3-1.7B can be compared across methods on
the tasks the Orthrus paper uses. Every drafting arm must reproduce the greedy stream of
the plain model while decoding faster, and its acceptance should match what training
measured.

# Setup

Data preparation: `workloads.evaluation.spec_bench.prepare`.

Orthrus weights: `workloads.evaluation.spec_bench.orthrus_export`.

Evaluation function: `workloads.evaluation.spec_bench.evaluate`.

# Results

Pending. The four benchmark tables are published; no evaluation job has finished.

# Conclusions

Pending.

# Changelog

- 2026-12-10: Added the instruct speculative decoding benchmark — four generation tasks
  shared with the Orthrus paper, one single-request job per arm and task, greedy
  trajectories with decode time and speculative counters. Scoring that needs code
  execution is left to a later sandboxed step.
- 2026-12-10: Added the Orthrus baseline as its own greedy loop: the trained block runs
  its diffusion pass in the proposer and the frozen backbone verifies with its standard
  path. The export audits every frozen tensor against the backbone snapshot. In a local
  two-row check the served drafts agreed with an independent pure-torch reference on
  28/31 and 30/31 positions, each difference at a near-tie. Drafted streams left the
  plain bf16 stream only where the float32 margin was at most 0.45 nat, and the plain
  bf16 stream itself left float32 greedy decoding at a 0.08-nat tie.
- 2026-12-10: Review fixes. The registry's inspection subprocess now finds the serving
  classes, the runtime pin is checked only when submitting, a retry of a finished table
  reports the stored measurements without building an engine, a torn last line is cut
  off, and the worker digest joined the resume identity.
- 2026-12-10: Recorded before any slot job: the slot exports compute all 32 slot rows
  per step whatever the offered draft count, and `orthrus-8` runs the full 32-row block,
  so those arms measure acceptance at eight drafts, not the speed of a block trained at
  eight.
- 2026-12-10: Each slot export is served at eight and at thirty-one drafts, the whole
  trained group; narrower exports are an open question until the full runs finish.
