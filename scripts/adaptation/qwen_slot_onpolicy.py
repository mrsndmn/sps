"""Launch or execute one phase of the on-policy trace family."""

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
from experiments.qwen_slot_onpolicy import (
    QwenSlotOnpolicy,
    TracePack,
    TraceSelect,
    TraceShard,
)


def requirements(run, runs):
    """Output directories whose result must exist before this phase may launch."""
    if isinstance(run, TraceSelect):
        return []
    if isinstance(run, TraceShard):
        return [(runs[("select", "select")].output, "selection.json")]
    return [
        (runs[(f"shard-{index}", "trace")].output, "done.json")
        for index in range(run.shards)
    ]


def launch_body(run, stage):
    from orchestration import mlspace_launch as jobs

    body = jobs.payload(
        "train", run.name, stage, "d.tarasov", "mrsndmn", training_gpus=run.gpus
    )
    action = (
        "select"
        if isinstance(run, TraceSelect)
        else "generate"
        if isinstance(run, TraceShard)
        else "pack"
    )
    worker = [run.script, run.name, run.phase, "--worker", action]
    python = str(run.runtime / "python") if isinstance(run, TraceShard) else str(PYTHON)
    body.update(
        script=shlex.join([python, *worker]),
        job_desc=f"sps-qwen-slot-onpolicy {run.name} {run.phase} #d.tarasov @mrsndmn",
    )
    return body


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("phase")
    parser.add_argument("--dry", action="store_true")
    parser.add_argument("--worker", choices=["select", "generate", "pack"])
    args = parser.parse_args()
    runs = {(run.name, run.phase): run for run in QwenSlotOnpolicy.experiment_configs()}
    run = runs.get((args.name, args.phase))
    if run is None:
        parser.error("Unknown experiment")
    if isinstance(run, TraceShard) and (run.runtime / "source-commit.txt").read_text().strip() != run.runtime_commit:
        raise RuntimeError("Unexpected vLLM runtime revision")
    if args.worker:
        if os.environ["SPS_JOB_OUTPUT"] != str(run.output):
            raise ValueError("Wrong worker output")
        work = Path(os.environ["SPS_JOB_WORK"])
        from workloads.adaptation.nemotron_traces import generate, pack, select_split

        if isinstance(run, TraceSelect):
            return select_split(run, work)
        if isinstance(run, TraceShard):
            return generate(run, work)
        return pack(run, work)

    from orchestration import mlspace_launch as jobs

    commit = jobs.git("rev-parse", "HEAD")
    stage = jobs.STAGING_ROOT / commit
    body = launch_body(run, stage)
    settings = asdict(run)
    if args.dry:
        return jobs.print_preview(body, run.output, stage, run.phase, settings=settings)
    for folder, marker in requirements(run, runs):
        if not (folder / marker).is_file():
            raise RuntimeError(f"Missing {marker} in {folder}")
    with jobs.submission_lock():
        receipt = jobs.SubmissionBatch(commit).submit(
            body, run.phase, run.name, run.output, settings=settings
        )
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
