"""Launch or execute one phase of the instruct speculative decoding benchmark."""

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import shlex
import sys

src = str(Path(__file__).resolve().parents[2] / "src")
sys.path.insert(0, src)
from experiments.environment import HF_HOME, PYTHON
from experiments.spec_bench import EAGLE, EAGLE_REVISION, SLOT_ROOT, SpecBenchData, SpecBenchEval
from workloads.evaluation.spec_bench import RUNTIME_COMMIT


def requirements(run):
    """Outputs that must exist before an arm may launch."""
    if run.phase == "prepare":
        return []
    needed = [(run.data, "manifest.json")]
    if run.definition.method == "slots":
        needed.append((SLOT_ROOT / run.definition.export / "train", "trained.json"))
    return needed


def check_weights(run):
    """Every weight the engine loads must already sit in the mirror that jobs read."""
    if run.phase == "prepare":
        return
    paths = [run.snapshot / "config.json"]
    if run.definition.method == "eagle3":
        paths.append(
            HF_HOME / f"hub/models--{EAGLE.replace('/', '--')}/snapshots/{EAGLE_REVISION}/config.json"
        )
    if run.definition.method == "slots":
        paths.append(SLOT_ROOT / run.definition.export / "train" / "model" / "config.json")
    for path in paths:
        if not path.is_file():
            raise RuntimeError(f"Missing {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("arm")
    parser.add_argument("task")
    parser.add_argument("--dry", action="store_true")
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    if args.arm == "data":
        if args.task != "prepare":
            parser.error("The data phase is named 'data prepare'")
        run = SpecBenchData()
        settings = {}
    else:
        runs = {(item.arm, item.task): item for item in SpecBenchEval.experiment_configs()[1:]}
        run = runs.get((args.arm, args.task))
        if run is None:
            parser.error("Unknown experiment")
        settings = dict(arm=asdict(run.definition), task=asdict(run.settings))

    from orchestration import mlspace_launch as jobs

    commit = jobs.git("rev-parse", "HEAD")
    stage = jobs.STAGING_ROOT / commit
    if args.worker:
        if os.environ["SPS_JOB_OUTPUT"] != str(run.output):
            raise ValueError("Wrong worker output")
        work = Path(os.environ["SPS_JOB_WORK"])
        if run.phase == "prepare":
            from workloads.evaluation.spec_bench import prepare

            return prepare(run, work)
        from workloads.evaluation.spec_bench import evaluate

        return evaluate(run, work)

    if run.phase == "prepare":
        body = jobs.payload("prepare", "data", stage, "d.tarasov", "mrsndmn", training_gpus=1)
        body.update(
            script=shlex.join([str(PYTHON), run.script, "data", "prepare", "--worker"]),
            job_desc="sps-spec-bench data prepare #d.tarasov @mrsndmn",
        )
    else:
        if (run.runtime / "source-commit.txt").read_text().strip() != RUNTIME_COMMIT:
            raise RuntimeError("Unexpected vLLM runtime")
        body = jobs.payload("eval", run.name, stage, "d.tarasov", "mrsndmn")
        body.update(
            script=shlex.join([str(run.runtime / "python"), run.script, run.arm, run.task, "--worker"]),
            job_desc=f"sps-spec-bench {run.name} #d.tarasov @mrsndmn",
        )
    if args.dry:
        return jobs.print_preview(body, run.output, stage, run.phase, settings=settings)
    # The data job only needs the hub; every later job needs its inputs in place.
    for folder, marker in requirements(run):
        if not (folder / marker).is_file():
            raise RuntimeError(f"Missing {marker} in {folder}")
    check_weights(run)
    with jobs.submission_lock():
        receipt = jobs.SubmissionBatch(commit).submit(
            body, run.phase, run.name, run.output, settings=settings
        )
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
