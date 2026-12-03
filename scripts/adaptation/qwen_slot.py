"""Launch or execute one registered Qwen SPS projection phase."""

import argparse
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import shlex
import sys

src = str(Path(__file__).resolve().parents[2] / "src")
sys.path.insert(0, src)
from experiments.environment import PYTHON
from experiments.qwen_slot import SlotRun


def vllm_worker(run, work):
    from vllm import ModelRegistry
    from workloads.evaluation.paper_benchmarks import Evaluator, evaluate

    os.environ["PYTHONPATH"] = src + os.pathsep + os.environ.get("PYTHONPATH", "")
    architecture = "SlotQwen3ForCausalLM"
    ModelRegistry.register_model(
        architecture, "workloads.serving.qwen_slot:SlotQwen3ForCausalLM"
    )
    bench = run.benchmarks()
    if run.phase == "probe":
        bench = replace(bench, model=work / "model")

    import torch
    from workloads.evaluation.paper_benchmarks import write_json

    reference = torch.load(
        bench.model.parent / "reference.pt", weights_only=True, map_location="cpu"
    )
    engine = Evaluator(bench)
    prompt = reference["prompt"]
    params = engine.params(
        temperature=0, max_tokens=1, prompt_logprobs=1, detokenize=False
    )
    (result,) = engine.generate([prompt], params)
    prefill = [
        entry[token].logprob
        for entry, token in zip(result.prompt_logprobs[1:], prompt[1:], strict=True)
    ]
    torch.testing.assert_close(
        torch.tensor(prefill),
        torch.tensor(reference["prompt_lp"]),
        atol=0.25,
        rtol=0.01,
    )
    first = reference["first"]
    # A normal two-token greedy request exercises the paged decode path.
    (result,) = engine.generate(
        [prompt],
        engine.params(
            temperature=0, max_tokens=2, ignore_eos=True, detokenize=False, logprobs=1
        ),
    )
    a, b = result.outputs[0].token_ids
    if a != first:
        raise RuntimeError(
            f"Different first greedy token on parity prompt: {a} versus {first}"
        )
    for i, (token, expected) in enumerate(
        ((a, reference["first_logprobs"]), (b, reference["second_logprobs"]))
    ):
        observed = result.outputs[0].logprobs[i][token].logprob
        if (
            abs(expected[token].item() - observed) > 0.25
            or (expected.max() - expected[token]).item() > 0.25
        ):
            raise RuntimeError(f"vLLM parity failed at generated token {i}")
    write_json(work / "parity.json", dict(prefill=prefill, generated=[a, b]))
    if run.phase == "eval":
        serving = Path(src) / "workloads/serving/qwen_slot.py"
        evaluate(
            bench,
            work,
            architecture=architecture,
            engine=engine,
            serving_source=serving,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode")
    parser.add_argument("phase")
    parser.add_argument("--dry", action="store_true")
    parser.add_argument("--worker", choices=["train", "vllm"])
    args = parser.parse_args()
    runs = {(r.mode, r.phase): r for r in SlotRun.experiment_configs()}
    run = runs.get((args.mode, args.phase))
    if run is None:
        parser.error("Unknown experiment")
    if (
        run.runtime / "source-commit.txt"
    ).read_text().strip() != run.benchmarks().runtime_commit:
        raise RuntimeError("Unexpected vLLM runtime")
    if args.worker:
        if os.environ["SPS_JOB_OUTPUT"] != str(run.output):
            raise ValueError("Wrong worker output")
        work = Path(os.environ["SPS_JOB_WORK"])
        if args.worker == "vllm":
            return vllm_worker(run, work)
        from workloads.adaptation.qwen_slot import train

        return train(run, work)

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
    if run.phase != "train":
        commands.append([str(run.runtime / "python"), *worker, "vllm"])
    body.update(
        script=" && ".join(shlex.join(cmd) for cmd in commands),
        job_desc=f"sps-qwen-slot {run.mode} {run.phase} #d.tarasov @mrsndmn",
    )
    settings = asdict(run)
    if args.dry:
        return jobs.print_preview(body, run.output, stage, run.phase, settings=settings)
    if run.dependency:
        dependency = runs[run.mode, run.dependency].output
        marker = "parity.json" if run.dependency == "probe" else "heldout.json"
        if not (dependency / marker).is_file():
            raise RuntimeError(f"Missing prior phase result in {dependency}")
    with jobs.submission_lock():
        receipt = jobs.SubmissionBatch(commit).submit(
            body, run.phase, run.mode, run.output, settings=settings
        )
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
