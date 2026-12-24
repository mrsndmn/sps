"""Launch or execute the XL chat line: corpus, SFT, loop evaluation, chat traces and drafters."""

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
from experiments.xl_chat_data import ChatCorpus, XlChatData
from experiments.xl_chat_drafter import ChatDraftEval, ChatDraftTrain, ChatTracePack, ChatTracePrompts, ChatTraceShard, XlChatDrafter
from experiments.xl_chat_drafter_ce import XlChatDrafterCE
from experiments.xl_chat_eval import MODELS, PROMPT_SETS, ChatExport, ChatGenerate, ChatLoops, XlChatEval
from experiments.xl_chat_train import ChatSftTrain, XlChatTrain

FAMILIES = (XlChatData, XlChatTrain, XlChatEval, XlChatDrafter, XlChatDrafterCE)
RUNTIME_USERS = (ChatGenerate, ChatTraceShard)
ACTIONS = {
    ChatCorpus: "prepare",
    ChatSftTrain: "train",
    ChatExport: "export",
    ChatGenerate: "generate",
    ChatLoops: "loops",
    ChatTracePrompts: "select",
    ChatTraceShard: "trace",
    ChatTracePack: "pack",
    ChatDraftTrain: "train",
    ChatDraftEval: "eval",
}


def all_runs():
    return [run for family in FAMILIES for run in family.experiment_configs()]


def requirements(run, runs):
    del runs
    data = run.root / "data"
    if isinstance(run, ChatCorpus):
        return []
    if isinstance(run, ChatSftTrain):
        needed = [(run.data_dir, "manifest.json"), (run.checkpoint.parent, run.checkpoint.name)]
        if run.phase == "train":
            needed.append((run.root / "sft" / run.arm / "probe", "probe.json"))
        return needed
    if isinstance(run, ChatExport):
        return [(run.checkpoint.parent, run.checkpoint.name)]
    if isinstance(run, ChatGenerate):
        return [
            (run.prompts_file.parent, run.prompts_file.name),
            (run.export, "export.json"),
            (run.export, "model.safetensors"),
        ]
    if isinstance(run, ChatLoops):
        return [
            (run.root / "generations" / model / prompts, "done.json")
            for model in MODELS
            for prompts in PROMPT_SETS
        ]
    if isinstance(run, ChatTracePrompts):
        return [(data, "manifest.json"), (data, "prompts.jsonl")]
    if isinstance(run, ChatTraceShard):
        return [
            (run.prompts_file.parent, run.prompts_file.name),
            (run.export, "export.json"),
            (run.export, "model.safetensors"),
        ]
    if isinstance(run, ChatTracePack):
        return [
            (run.prompts_file.parent, run.prompts_file.name),
            *((shard, "done.json") for shard in run.shard_outputs),
        ]
    if isinstance(run, ChatDraftEval):
        return [
            (run.prompts_file.parent, run.prompts_file.name),
            (run.generations, "done.json"),
            (run.draft.parent, run.draft.name),
            (run.checkpoint.parent, run.checkpoint.name),
        ]
    return [(run.data_dir, "manifest.json"), (run.checkpoint.parent, run.checkpoint.name)]


def launch_body(run, stage):
    from orchestration import mlspace_launch as jobs
    from experiments.job_payload import training_payload

    if isinstance(run, (ChatSftTrain, ChatDraftTrain)) and not isinstance(run, ChatDraftEval):
        return training_payload(jobs, run, stage, "xl-chat")
    body = jobs.payload(
        "train", run.name, stage, "d.tarasov", "mrsndmn", training_gpus=run.gpus
    )
    action = ACTIONS[type(run)]
    python = run.runtime / "python" if isinstance(run, RUNTIME_USERS) else PYTHON
    worker = [run.script, run.name, run.phase, "--worker", action]
    body.update(
        script=shlex.join([str(python), *worker]),
        job_desc=f"xl-chat {run.name} {run.phase} #d.tarasov @mrsndmn",
    )
    return body


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("phase")
    parser.add_argument("--dry", action="store_true")
    parser.add_argument("--worker", choices=["prepare", "train", "export", "generate", "loops", "select", "trace", "pack", "eval"])
    args = parser.parse_args()
    runs = {(run.name, run.phase): run for run in all_runs()}
    run = runs.get((args.name, args.phase))
    if run is None:
        parser.error("Unknown experiment")
    if isinstance(run, RUNTIME_USERS) and (run.runtime / "source-commit.txt").read_text().strip() != run.runtime_commit:
        raise RuntimeError("Unexpected vLLM runtime revision")
    if args.worker:
        if args.worker != ACTIONS[type(run)]:
            parser.error("Wrong worker action")
        if os.environ["SPS_JOB_OUTPUT"] != str(run.output):
            raise ValueError("Wrong worker output")
        work = Path(os.environ["SPS_JOB_WORK"])
        if isinstance(run, ChatCorpus):
            from workloads.data.xl_chat_corpus import prepare

            return prepare(run, work)
        if isinstance(run, (ChatSftTrain,)):
            from workloads.adaptation.xl_chat_train import train

            return train(run, work)
        if isinstance(run, ChatDraftEval):
            from workloads.evaluation.xl_chat_draft_eval import evaluate

            return evaluate(run, work)
        if isinstance(run, ChatDraftTrain):
            from workloads.adaptation.sps_xl_onpolicy_train import train

            return train(run, work)
        if isinstance(run, ChatTracePrompts):
            from workloads.data.xl_chat_traces import select_prompts

            return select_prompts(run, work)
        if isinstance(run, ChatTraceShard):
            from workloads.data.xl_chat_traces import generate

            return generate(run, work)
        if isinstance(run, ChatTracePack):
            from workloads.data.xl_chat_traces import pack_traces_job

            return pack_traces_job(run, work)
        from workloads.evaluation import xl_chat_eval as worker

        if isinstance(run, ChatExport):
            return worker.export(run, work)
        if isinstance(run, ChatGenerate):
            return worker.generate(run, work)
        return worker.loops(run, work)

    from orchestration import mlspace_launch as jobs

    commit = jobs.git("rev-parse", "HEAD")
    stage = jobs.STAGING_ROOT / commit
    body = launch_body(run, stage)
    if args.dry:
        return jobs.print_preview(
            body, run.output, stage, run.phase, settings=asdict(run)
        )
    if isinstance(run, (ChatSftTrain, ChatDraftTrain)) and not run.checkpoint.is_file():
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
