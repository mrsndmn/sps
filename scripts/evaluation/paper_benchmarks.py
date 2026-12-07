"""Launch or run a sequential final-checkpoint benchmark suite."""
import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path
import shlex
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from experiments.paper_benchmarks import BaseModelBenchmarks, PaperBenchmarks


def main():
    runs = {run.name: run for run in (*PaperBenchmarks.experiment_configs(),
                                      *BaseModelBenchmarks.experiment_configs())}
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=runs)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry", action="store_true")
    mode.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    run = runs[args.name]
    runtime = run.runtime
    if (runtime / "source-commit.txt").read_text().strip() != run.runtime_commit:
        raise RuntimeError("Unexpected vLLM runtime revision")
    if args.worker:
        from workloads.evaluation.paper_benchmarks import evaluate

        if os.environ.get("SPS_JOB_OUTPUT") != str(run.output):
            parser.error("Worker requires its MLSpace publication directory")
        return evaluate(run, Path(os.environ["SPS_JOB_WORK"]), architecture=run.architecture)
    from orchestration import mlspace_launch as jobs

    commit = jobs.git("rev-parse", "HEAD")
    stage = jobs.STAGING_ROOT / commit
    body = jobs.payload("eval", run.name, stage, "d.tarasov", "mrsndmn")
    body.update(job_desc=f"sps-paper-benchmarks {run.name} #d.tarasov @mrsndmn",
                script=shlex.join([str(runtime / "python"), run.script, run.name, "--worker"]))
    settings = dict(checkpoint=str(run.model), architecture=run.architecture,
                    tasks=[asdict(task) for task in run.tasks],
                    generation_tokens=run.generation_tokens, context=run.context, runtime=run.runtime_commit)
    if args.dry:
        return jobs.print_preview(body, run.output, stage, "eval", settings=settings)
    with jobs.submission_lock():
        receipt = jobs.SubmissionBatch(commit).submit(body, "eval", run.name, run.output, settings=settings)
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
