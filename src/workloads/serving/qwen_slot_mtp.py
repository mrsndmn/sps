"""Self-speculative MTP serving gate and benchmark for the slot arms.

The trained checkpoints keep the real path bitwise frozen, so the verifier is
the base Qwen3 and the SPS side (slot projections plus horizon heads) only
drafts. The greedy gate asserts the emitted stream equals the base oracle,
then the paper benchmark protocol is scored with the speculative engine and a
decode sweep measures the speedup over the base model alone.
"""

from dataclasses import replace
from functools import partial
import json
import os
import random
import time
from pathlib import Path

import torch

from workloads.evaluation.paper_benchmarks import (
    Evaluator,
    digest,
    evaluate,
    fewshot_prefixes,
    write_json,
)


def base_reference(run, work):
    """Base Qwen3 greedy oracle on the published parity prompt (training env)."""
    from transformers import AutoModelForCausalLM

    parent = torch.load(
        run.parent_export.parent / "reference.pt", weights_only=True, map_location="cpu"
    )
    prompt = parent["prompt"]
    device = torch.device("cuda")
    model = (
        AutoModelForCausalLM.from_pretrained(run.snapshot, dtype=torch.bfloat16)
        .eval()
        .to(device)
    )
    ids = torch.tensor([prompt], device=device)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(ids).logits.float().log_softmax(-1)
        first = int(logits[0, -1].argmax())
        prompt_lp = logits[0, :-1].gather(1, ids[0, 1:, None]).flatten().tolist()
        first_logprobs = logits[0, -1].cpu()
        second_logprobs = (
            model(torch.tensor([prompt + [first]], device=device))
            .logits[:, -1]
            .float()
            .log_softmax(-1)[0]
            .cpu()
        )
    write_json(
        work / "base-reference.json",
        dict(
            prompt=prompt,
            prompt_lp=prompt_lp,
            first=first,
            first_logprobs=first_logprobs.tolist(),
            second_logprobs=second_logprobs.tolist(),
            snapshot=digest(run.snapshot / "model.safetensors"),
        ),
    )


def verify_stream(engine, reference):
    """The speculative engine must reproduce the base greedy stream exactly."""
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
            abs(expected[token] - observed) > 0.25
            or (max(expected) - expected[token]) > 0.25
        ):
            raise RuntimeError(f"vLLM parity failed at generated token {i}")
    return dict(prefill=prefill, generated=[a, b])


def sweep_prompts(bench, run, encoder):
    import pyarrow.parquet as pq

    task = next(t for t in bench.tasks if t.name == "gsm8k")
    docs = pq.read_table(task.path()).to_pylist()
    prefixes = fewshot_prefixes(task)["gsm8k"]
    rng = random.Random(run.seed)
    selected = rng.sample(range(len(docs)), run.sweep_rows)
    return [
        encoder(prefixes + "Question: " + docs[i]["question"] + "\nAnswer:")
        for i in selected
    ]


def decode_sweep(engine, prompts, run, warmup=2):
    params = engine.params(temperature=0, max_tokens=run.sweep_tokens)
    samples = []
    for index, ids in enumerate(prompts):
        torch.cuda.synchronize()
        started = time.perf_counter()
        (result,) = engine.generate([ids], params)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        samples.append(
            dict(
                index=index,
                prompt_tokens=len(ids),
                output_tokens=len(result.outputs[0].token_ids),
                seconds=elapsed,
                warmup=index < warmup,
            )
        )
    measured = [s for s in samples if not s["warmup"]]
    tokens = sum(s["output_tokens"] for s in measured)
    seconds = sum(s["seconds"] for s in measured)
    return dict(
        samples=samples,
        tokens=tokens,
        seconds=seconds,
        tokens_per_second=tokens / seconds if seconds else None,
    )


def counters(engine):
    """Lifetime spec-decode Prometheus counters, keyed by metric name."""
    return {
        metric.name: getattr(metric, "value", getattr(metric, "values", None))
        for metric in engine.model.get_metrics()
        if "spec_decode" in metric.name
    }


def counter_deltas(before, after):
    """Sweep-window counter increments; per-position vectors subtract element-wise."""
    deltas = {}
    for name, value in after.items():
        if name not in before:
            continue
        previous = before[name]
        if isinstance(value, list):
            deltas[name] = [total - warm for total, warm in zip(value, previous, strict=True)]
        else:
            deltas[name] = value - previous
    return deltas


def speculative_config(run):
    return {
        "method": "custom_class",
        "model": "vllm.v1.spec_decode.sps_proposer.SPSProposer",
        "num_speculative_tokens": run.horizons - 1,
    }


def eval_worker(run, work):
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"
    # The runtime launcher strips PYTHONPATH to the fork's site-packages; the
    # registry inspection subprocess needs the repo src to import the class.
    os.environ["PYTHONPATH"] = (
        str(Path(__file__).resolve().parents[2])
        + os.pathsep
        + os.environ.get("PYTHONPATH", "")
    )
    from vllm import ModelRegistry

    architecture = "SlotQwen3ForCausalLM"
    ModelRegistry.register_model(
        architecture, "workloads.serving.qwen_slot:SlotQwen3ForCausalLM"
    )
    bench = run.benchmarks()
    if (run.runtime / "source-commit.txt").read_text().strip() != bench.runtime_commit:
        raise RuntimeError("Unexpected vLLM runtime")
    from transformers import AutoTokenizer

    reference = json.loads((work / "base-reference.json").read_text())
    if reference["snapshot"] != digest(run.snapshot / "model.safetensors"):
        raise RuntimeError("Base snapshot does not match the recorded oracle")
    tokenizer = AutoTokenizer.from_pretrained(bench.model, local_files_only=True)
    encoder = partial(tokenizer.encode, add_special_tokens=False)
    prompts = sweep_prompts(bench, run, encoder)

    base_engine = Evaluator(replace(bench, model=run.snapshot))
    base_sweep = decode_sweep(base_engine, prompts, run)
    del base_engine.model
    torch.cuda.empty_cache()

    # Log stats must be on for the spec-decode counters at the end.
    engine = Evaluator(
        bench,
        speculative_config=speculative_config(run),
        disable_log_stats=False,
    )
    parity = verify_stream(engine, reference)
    write_json(work / "parity.json", parity)
    evaluate(
        bench,
        work,
        architecture=architecture,
        engine=engine,
        serving_source=[
            Path(__file__).with_name("qwen_slot.py"),
            Path(__file__).with_name("slot_route.py"),
        ],
    )
    before = counters(engine)
    mtp_sweep = decode_sweep(engine, prompts, run)
    after = counters(engine)
    write_json(
        work / "serving.json",
        dict(
            base=base_sweep,
            mtp=mtp_sweep,
            speedup=base_sweep["tokens_per_second"] / mtp_sweep["tokens_per_second"]
            if mtp_sweep["tokens_per_second"]
            else None,
            spec_counters_total=after,
            spec_counters_sweep=counter_deltas(before, after),
        ),
    )
