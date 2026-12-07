"""Launch or execute one registered Qwen SPS-MTP adaptation phase."""

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import shlex
import sys

src = str(Path(__file__).resolve().parents[2] / "src")
sys.path.insert(0, src)
from experiments.environment import PYTHON
from experiments.qwen_slot_mtp import SlotMTPRun


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode")
    parser.add_argument("phase")
    parser.add_argument("--dry", action="store_true")
    parser.add_argument("--worker", choices=["train"])
    args = parser.parse_args()
    runs = {(r.mode, r.phase): r for r in SlotMTPRun.experiment_configs()}
    run = runs.get((args.mode, args.phase))
    if run is None:
        parser.error("Unknown experiment")
    if run.phase == "eval":
        raise NotImplementedError("MTP evaluation is implemented after training completes")
    if args.worker:
        if os.environ["SPS_JOB_OUTPUT"] != str(run.output):
            raise ValueError("Wrong worker output")
        work = Path(os.environ["SPS_JOB_WORK"])
        from workloads.adaptation.qwen_slot_mtp import train

        return train(run, work)

    from orchestration import mlspace_launch as jobs

    commit = jobs.git("rev-parse", "HEAD")
    stage = jobs.STAGING_ROOT / commit
    body = jobs.payload(
        "train", run.mode, stage, "d.tarasov", "mrsndmn", training_gpus=run.gpus
    )
    worker = [run.script, run.mode, run.phase, "--worker", "train"]
    command = [
        str(PYTHON),
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc-per-node={run.gpus}",
        *worker,
    ]
    body.update(
        script=" && ".join([shlex.join(command)]),
        job_desc=f"sps-qwen-slot-mtp {run.mode} {run.phase} #d.tarasov @mrsndmn",
    )
    settings = asdict(run)
    if args.dry:
        return jobs.print_preview(body, run.output, stage, run.phase, settings=settings)
    if run.dependency:
        dependency = runs[run.mode, run.dependency].output
        marker = "probe.json" if run.dependency == "probe" else "heldout.json"
        if not (dependency / marker).is_file():
            raise RuntimeError(f"Missing prior phase result in {dependency}")
    with jobs.submission_lock():
        receipt = jobs.SubmissionBatch(commit).submit(
            body, run.phase, run.mode, run.output, settings=settings
        )
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
