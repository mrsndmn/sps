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
from experiments.spec_bench import EAGLE, EAGLE_REVISION, SLOT_ROOT, SpecBenchData, SpecBenchEval, SpecBenchWeights
from workloads.evaluation.spec_bench import RUNTIME_COMMIT

# The two preparation phases and the worker function each one runs.
PREPARE = {"data": (SpecBenchData, "prepare"), "orthrus-weights": (SpecBenchWeights, "orthrus_export")}


def requirements(run):
    """Outputs that must exist before an arm may launch."""
    if run.phase == "prepare":
        return []
    needed = [(run.data, "manifest.json")]
    if run.definition.method in ("slots", "anchored_slots"):
        needed.append((SLOT_ROOT / run.definition.export / "train", "trained.json"))
    if run.definition.method == "orthrus":
        needed.append((run.weights, "weights.json"))
    return needed


def check_weights(run):
    """Every weight the engine loads must already sit in the mirror that jobs read."""
    if run.phase == "prepare":
        return
    method = run.definition.method
    paths = [run.snapshot / "config.json"]
    if method == "eagle3":
        paths.append(
            HF_HOME / f"hub/models--{EAGLE.replace('/', '--')}/snapshots/{EAGLE_REVISION}/config.json"
        )
    if method in ("slots", "anchored_slots"):
        paths.append(SLOT_ROOT / run.definition.export / "train" / "model" / "config.json")
    if method == "orthrus":
        paths.append(run.weights / "model" / "config.json")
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
    if args.arm in PREPARE:
        if args.task != "prepare":
            parser.error(f"The {args.arm} phase is named '{args.arm} prepare'")
        run = PREPARE[args.arm][0]()
        settings = {}
    else:
        runs = {(item.arm, item.task): item for item in SpecBenchEval.experiment_configs() if isinstance(item, SpecBenchEval)}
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
            from workloads.evaluation import spec_bench as bench

            return getattr(bench, PREPARE[args.arm][1])(run, work)
        from workloads.evaluation.spec_bench import evaluate

        return evaluate(run, work)

    if run.phase == "prepare":
        body = jobs.payload("prepare", args.arm, stage, "d.tarasov", "mrsndmn", training_gpus=1)
        body.update(
            script=shlex.join([str(PYTHON), run.script, args.arm, "prepare", "--worker"]),
            job_desc=f"sps-spec-bench {args.arm} prepare #d.tarasov @mrsndmn",
        )
    else:
        body = jobs.payload("eval", run.name, stage, "d.tarasov", "mrsndmn")
        body.update(
            script=shlex.join([str(run.runtime / "python"), run.script, run.arm, run.task, "--worker"]),
            job_desc=f"sps-spec-bench {run.name} #d.tarasov @mrsndmn",
        )
    if args.dry:
        return jobs.print_preview(body, run.output, stage, run.phase, settings=settings)
    if run.phase == "eval" and (run.runtime / "source-commit.txt").read_text().strip() != RUNTIME_COMMIT:
        raise RuntimeError("Unexpected vLLM runtime")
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
