"""Launch or execute one phase of the Orthrus-recipe anchored slot family."""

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
from experiments.qwen_slot_orthrus import SlotOrthrusData, SlotOrthrusRun, check_corpus

MARKERS = {"data": "manifest.json", "probe": "probe.json", "short": "trained.json"}


def requirements(run, runs):
    """Output directories whose result must exist before this phase may launch."""
    if run.phase == "prepare":
        return []
    needed = [(run.root / "data", MARKERS["data"])]
    for dependency in run.dependencies:
        needed.append((runs[run.config, dependency].output, MARKERS[dependency]))
    return needed


def launch_body(run, stage):
    """The MLSpace payload: one torchrun per single node, or one MPI process per GPU."""
    from orchestration import mlspace_launch as jobs

    per_node = run.gpus // run.nodes
    body = jobs.payload(
        "train", run.name, stage, "d.tarasov", "mrsndmn", training_gpus=per_node
    )
    worker = [run.script, run.name, run.phase, "--worker"]
    if run.phase == "prepare":
        commands = [[str(PYTHON), *worker, "prepare"]]
    elif run.nodes > 1:
        # MLSpace starts `per_node` processes on every node as MPI ranks, and the
        # publication wrapper hands every rank its rendezvous environment.
        body.update(n_workers=run.nodes, processes_per_worker=per_node)
        body["env_variables"].update(
            SPS_MPI_NODES=str(run.nodes), SPS_MPI_GPUS_PER_NODE=str(per_node)
        )
        commands = [[str(PYTHON), *worker, "train"]]
    else:
        commands = [
            [
                str(PYTHON),
                "-m",
                "torch.distributed.run",
                "--standalone",
                f"--nproc-per-node={run.gpus}",
                *worker,
                "train",
            ]
        ]
    body.update(
        script=" && ".join(shlex.join(cmd) for cmd in commands),
        job_desc=f"sps-qwen-slot-orthrus {run.name} {run.phase} #d.tarasov @mrsndmn",
    )
    return body


def check_selection(run):
    """The full run starts only for configurations recorded after the short runs."""
    selection = run.root / "selection.json"
    recorded = json.loads(selection.read_text()).get("configs", ()) if selection.is_file() else ()
    if run.config not in recorded:
        raise RuntimeError(f"Record {run.config} in {selection} after reviewing the short runs")


def check_probe(runs):
    """One probe of the current code must have run across nodes before any full run."""
    probes = [run for (_, phase), run in runs.items() if phase == "probe" and run.nodes > 1]
    if not any((run.output / "probe.json").is_file() for run in probes):
        raise RuntimeError(f"Missing probe.json in {probes[0].output}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("phase")
    parser.add_argument("--dry", action="store_true")
    parser.add_argument("--worker", choices=["prepare", "train"])
    args = parser.parse_args()
    runs = {(run.name, run.phase): run for run in SlotOrthrusRun.experiment_configs()}
    run = runs.get((args.name, args.phase))
    if run is None:
        parser.error("Unknown experiment")
    if args.worker:
        if os.environ["SPS_JOB_OUTPUT"] != str(run.output):
            raise ValueError("Wrong worker output")
        work = Path(os.environ["SPS_JOB_WORK"])
        if isinstance(run, SlotOrthrusData):
            from workloads.adaptation.nemotron_corpus import prepare

            return prepare(run, work)
        from workloads.adaptation.qwen_slot_orthrus import train

        return train(run, work)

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
    check_corpus(run)
    if run.phase == "train":
        check_probe(runs)
        check_selection(run)
    with jobs.submission_lock():
        receipt = jobs.SubmissionBatch(commit).submit(
            body, run.phase, run.name, run.output, settings=settings
        )
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
