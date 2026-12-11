"""Launch or execute one phase of the anchored drafting on the pretrained transformers."""

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys

src = str(Path(__file__).resolve().parents[2] / "src")
sys.path.insert(0, src)
from experiments.sps_xl_anchors import DraftProbe

MARKERS = {"probe": "probe.json"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("phase")
    parser.add_argument("--dry", action="store_true")
    parser.add_argument("--worker", choices=["train"])
    args = parser.parse_args()
    runs = {(run.name, run.phase): run for run in DraftProbe.experiment_configs()}
    run = runs.get((args.name, args.phase))
    if run is None:
        parser.error("Unknown experiment")
    if args.worker:
        if os.environ["SPS_JOB_OUTPUT"] != str(run.output):
            raise ValueError("Wrong worker output")
        from workloads.adaptation.sps_xl_anchors import train

        return train(run, Path(os.environ["SPS_JOB_WORK"]))

    from orchestration import mlspace_launch as jobs

    commit = jobs.git("rev-parse", "HEAD")
    stage = jobs.STAGING_ROOT / commit
    from experiments.job_payload import training_payload

    body = training_payload(jobs, run, stage, "sps-xl-anchors")
    if args.dry:
        return jobs.print_preview(body, run.output, stage, run.phase, settings=asdict(run))
    if run.phase != "probe":
        probe = runs[run.name, "probe"].output
        if not (probe / MARKERS["probe"]).is_file():
            raise RuntimeError(f"Missing {MARKERS['probe']} in {probe}")
    with jobs.submission_lock():
        receipt = jobs.SubmissionBatch(commit).submit(
            body, run.phase, run.name, run.output, settings=asdict(run)
        )
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
