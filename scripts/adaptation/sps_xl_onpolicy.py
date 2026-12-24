"""Launch or execute the on-policy FineWeb-Edu trace stages for the XL backbones."""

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
from experiments.sps_xl_onpolicy import (
    DraftTrain,
    ExportBackbone,
    SpsXlOnpolicy,
    TracePack,
    TracePrompts,
    TraceShard,
)

ACTIONS = {
    ExportBackbone: "export",
    TracePrompts: "select",
    TraceShard: "generate",
    TracePack: "pack",
    DraftTrain: "train",
}


def requirements(run, runs):
    del runs
    if isinstance(run, (ExportBackbone, TracePrompts)):
        return []
    if isinstance(run, TraceShard):
        return [
            (run.prompts.parent, "manifest.json"),
            (run.export, "export.json"),
            (run.export, "model.safetensors"),
        ]
    if isinstance(run, DraftTrain):
        return [
            (run.data_dir, "manifest.json"),
            (run.checkpoint.parent, run.checkpoint.name),
        ]
    return [
        (run.prompts.parent, "manifest.json"),
        *((shard, "done.json") for shard in run.shard_outputs),
    ]


def launch_body(run, stage):
    from orchestration import mlspace_launch as jobs
    from experiments.job_payload import training_payload

    if isinstance(run, DraftTrain):
        return training_payload(jobs, run, stage, "xl-onpolicy")
    body = jobs.payload(
        "train", run.name, stage, "d.tarasov", "mrsndmn", training_gpus=run.gpus
    )
    action = ACTIONS[type(run)]
    python = run.runtime / "python" if isinstance(run, TraceShard) else PYTHON
    worker = [run.script, run.name, run.phase, "--worker", action]
    body.update(
        script=shlex.join([str(python), *worker]),
        job_desc=f"sps-xl-onpolicy {run.name} {run.phase} #d.tarasov @mrsndmn",
    )
    return body


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("phase")
    parser.add_argument("--dry", action="store_true")
    parser.add_argument("--worker", choices=["export", "select", "generate", "pack", "train"])
    args = parser.parse_args()
    runs = {(run.name, run.phase): run for run in SpsXlOnpolicy.experiment_configs()}
    run = runs.get((args.name, args.phase))
    if run is None:
        parser.error("Unknown experiment")
    if isinstance(run, TraceShard) and (run.runtime / "source-commit.txt").read_text().strip() != run.runtime_commit:
        raise RuntimeError("Unexpected vLLM runtime revision")
    if args.worker:
        if args.worker != ACTIONS[type(run)]:
            parser.error("Wrong worker action")
        if os.environ["SPS_JOB_OUTPUT"] != str(run.output):
            raise ValueError("Wrong worker output")
        work = Path(os.environ["SPS_JOB_WORK"])
        from workloads.adaptation import sps_xl_onpolicy as worker

        if isinstance(run, ExportBackbone):
            return worker.export_backbone(run, work)
        if isinstance(run, TracePrompts):
            return worker.select_prompts(run, work)
        if isinstance(run, TraceShard):
            return worker.generate(run, work)
        if isinstance(run, DraftTrain):
            from workloads.adaptation.sps_xl_onpolicy_train import train

            return train(run, work)
        return worker.pack(run, work)

    from orchestration import mlspace_launch as jobs

    commit = jobs.git("rev-parse", "HEAD")
    stage = jobs.STAGING_ROOT / commit
    body = launch_body(run, stage)
    if args.dry:
        return jobs.print_preview(
            body, run.output, stage, run.phase, settings=asdict(run)
        )
    if isinstance(run, ExportBackbone) and not run.checkpoint.is_file():
        raise FileNotFoundError(f"Missing checkpoint {run.checkpoint}")
    for folder, marker in requirements(run, runs):
        if not (folder / marker).is_file():
            raise RuntimeError(f"Missing {marker} in {folder}")
    with jobs.submission_lock():
        receipt = jobs.SubmissionBatch(commit).submit(
            body, run.phase, run.name, run.output, settings=asdict(run)
        )
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
