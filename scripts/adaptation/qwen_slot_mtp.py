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
    parser.add_argument("--worker", choices=["train", "reference", "vllm"])
    args = parser.parse_args()
    runs = {(r.mode, r.phase): r for r in SlotMTPRun.experiment_configs()}
    run = runs.get((args.mode, args.phase))
    if run is None:
        parser.error("Unknown experiment")
    if args.worker:
        if os.environ["SPS_JOB_OUTPUT"] != str(run.output):
            raise ValueError("Wrong worker output")
        work = Path(os.environ["SPS_JOB_WORK"])
        if args.worker == "train":
            from workloads.adaptation.qwen_slot_mtp import train

            return train(run, work)
        from workloads.serving.qwen_slot_mtp import base_reference, eval_worker

        if args.worker == "reference":
            return base_reference(run, work)
        return eval_worker(run, work)

    if (
        run.runtime / "source-commit.txt"
    ).read_text().strip() != run.benchmarks().runtime_commit:
        raise RuntimeError("Unexpected vLLM runtime")

    from orchestration import mlspace_launch as jobs

    commit = jobs.git("rev-parse", "HEAD")
    stage = jobs.STAGING_ROOT / commit
    body = jobs.payload(
        "eval" if run.phase == "eval" else "train",
        run.mode,
        stage,
        "d.tarasov",
        "mrsndmn",
        training_gpus=run.gpus,
    )
    worker = [run.script, run.mode, run.phase, "--worker"]
    commands = []
    if run.phase != "eval":
        commands.append(
            [
                str(PYTHON),
                "-m",
                "torch.distributed.run",
                "--standalone",
                f"--nproc-per-node={run.gpus}",
                *worker,
                "train",
            ]
        )
    else:
        commands.append([str(PYTHON), *worker, "reference"])
        commands.append([str(run.runtime / "python"), *worker, "vllm"])
    body.update(
        script=" && ".join(shlex.join(cmd) for cmd in commands),
        job_desc=f"sps-qwen-slot-mtp {run.mode} {run.phase} #d.tarasov @mrsndmn",
    )
    settings = asdict(run)
    if args.dry:
        return jobs.print_preview(body, run.output, stage, run.phase, settings=settings)
    if run.dependency:
        dependency = runs[run.mode, run.dependency].output
        marker = (
            "probe.json"
            if run.dependency == "probe"
            else "trained.json"
            if run.dependency == "train"
            else "evaluated.json"
        )
        if not (dependency / marker).is_file():
            raise RuntimeError(f"Missing prior phase result in {dependency}")
    with jobs.submission_lock():
        receipt = jobs.SubmissionBatch(commit).submit(
            body, run.phase, run.mode, run.output, settings=settings
        )
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
