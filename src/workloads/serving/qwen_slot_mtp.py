"""Self-speculative MTP serving gate and benchmark for the slot arms.

The trained checkpoints keep the real path bitwise frozen, so the verifier is
the base Qwen3 and the SPS side (slot projections plus horizon heads) only
drafts, from a slot group anchored on the pending token. The greedy gate
asserts the emitted stream equals the base model served by the same runtime
without speculative decoding, then the paper benchmark protocol is scored with
the speculative engine and a decode sweep measures the speedup over the base
model alone.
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
from workloads.evaluation.spec_bench import anchored_export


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
    write_json(
        work / "base-reference.json",
        dict(
            prompt=prompt,
            prompt_lp=prompt_lp,
            first=first,
            snapshot=digest(run.snapshot / "model.safetensors"),
        ),
    )


# The first prefill position attends over a single token, so its tail logprobs
# are numerically fragile: bf16 rounding differences between the width-5
# interleaved GEMMs and the base-alone GEMMs move the mass by ~0.1 and rare
# tokens by ~1-2, and even base vLLM versus plain transformers differs ~0.6
# there (positions 1+ agree to ~0.01). The band is a numeric tolerance for the
# target-token logprob; structural corruption at this position is caught by the
# exact top-1 identity check (serving a slot row flips the top-1), and by the
# strict positions plus the greedy stream everywhere else.
POSITION0_BAND = 3.0


def capture_parity(engine, prompt, max_tokens=2):
    """Snapshot the base-alone engine's prefill logprobs and greedy stream."""
    params = engine.params(
        temperature=0, max_tokens=1, prompt_logprobs=1, detokenize=False
    )
    (result,) = engine.generate([prompt], params)
    entries = result.prompt_logprobs[1:]
    prompt_lp = [
        entry[token].logprob
        for entry, token in zip(entries, prompt[1:], strict=True)
    ]
    top1 = [max(entry, key=lambda t: entry[t].logprob) for entry in entries]
    # A normal two-token greedy request exercises the paged decode path.
    (result,) = engine.generate(
        [prompt],
        engine.params(
            temperature=0, max_tokens=max_tokens, ignore_eos=True, detokenize=False,
            logprobs=1,
        ),
    )
    return dict(
        prompt=prompt,
        prompt_lp=prompt_lp,
        top1=top1,
        stream=result.outputs[0].token_ids,
        max_tokens=max_tokens,
        generated_logprobs=[
            {token: entry.logprob for token, entry in d.items()}
            for d in result.outputs[0].logprobs
        ],
    )


def verify_stream(engine, base):
    """The speculative engine must reproduce the base-alone greedy stream.

    The verifier is base Qwen3 by construction (frozen real path), so the gate
    reference is the base model served by the same vLLM runtime without
    speculative decoding. Well-conditioned positions and the greedy decode
    step must match tightly; the first prefill position is gated by top-1
    identity and a wide band (see POSITION0_BAND).
    """
    prompt = base["prompt"]
    params = engine.params(
        temperature=0, max_tokens=1, prompt_logprobs=1, detokenize=False
    )
    (result,) = engine.generate([prompt], params)
    entries = result.prompt_logprobs[1:]
    prefill = [
        entry[token].logprob
        for entry, token in zip(entries, prompt[1:], strict=True)
    ]
    top1 = [max(entry, key=lambda t: entry[t].logprob) for entry in entries]
    deltas = [s - b for s, b in zip(prefill, base["prompt_lp"], strict=True)]
    torch.testing.assert_close(
        torch.tensor(prefill[1:]),
        torch.tensor(base["prompt_lp"][1:]),
        atol=0.25,
        rtol=0.01,
        msg="Speculative prefill diverges from base-alone at well-conditioned positions",
    )
    if top1[0] != base["top1"][0]:
        raise RuntimeError(
            f"Different top-1 token at the first prefill position: "
            f"{top1[0]} versus base {base['top1'][0]}"
        )
    if abs(deltas[0]) > POSITION0_BAND:
        raise RuntimeError(
            f"First prefill position logprob off by {deltas[0]:.3f} "
            f"from base (band {POSITION0_BAND})"
        )
    (result,) = engine.generate(
        [prompt],
        engine.params(
            temperature=0,
            max_tokens=base["max_tokens"],
            ignore_eos=True,
            detokenize=False,
            logprobs=1,
        ),
    )
    stream = result.outputs[0].token_ids
    if stream != base["stream"]:
        raise RuntimeError(
            f"Speculative greedy stream {stream} differs from base {base['stream']}"
        )
    for i, token in enumerate(stream):
        expected = base["generated_logprobs"][i]
        observed = result.outputs[0].logprobs[i][token].logprob
        # Greedy logprobs dicts dedup to the sampled token (top-1 == sampled),
        # so only the sampled-token closeness check can fire.
        if abs(expected[token] - observed) > 0.25:
            raise RuntimeError(f"vLLM parity failed at generated token {i}")
    return dict(
        base_prompt_lp=base["prompt_lp"],
        spec_prompt_lp=prefill,
        deltas=deltas,
        position0=dict(
            base_top1=base["top1"][0],
            spec_top1=top1[0],
            delta=deltas[0],
            band=POSITION0_BAND,
        ),
        base_stream=base["stream"],
        spec_stream=stream,
    )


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


ARCHITECTURE = "AnchoredSlotQwen3ForCausalLM"


def speculative_config(run):
    return {
        "method": "custom_class",
        "model": "workloads.serving.qwen_slot_anchored.AnchoredSlotProposer",
        "num_speculative_tokens": run.horizons - 1,
    }


def served_export(run, work):
    """The export as the benchmark loads it: under the anchored class, from a copy."""
    bench = run.benchmarks()
    return replace(bench, model=anchored_export(bench.model, work))


def speculative_engine(served, config):
    """Build the speculative engine; log stats stay on for the spec-decode counters."""
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"
    # The runtime launcher strips PYTHONPATH to the fork's site-packages; the
    # registry inspection subprocess needs the repo src to import the class.
    os.environ["PYTHONPATH"] = (
        str(Path(__file__).resolve().parents[2])
        + os.pathsep
        + os.environ.get("PYTHONPATH", "")
    )
    from vllm import ModelRegistry

    ModelRegistry.register_model(
        ARCHITECTURE, "workloads.serving.qwen_slot_anchored:AnchoredSlotQwen3ForCausalLM"
    )
    return Evaluator(served, speculative_config=config, disable_log_stats=False)


def eval_worker(run, work):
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
    base_parity = capture_parity(base_engine, reference["prompt"])
    del base_engine.model
    torch.cuda.empty_cache()

    served = served_export(run, work)
    engine = speculative_engine(served, speculative_config(run))
    parity = verify_stream(engine, base_parity)
    write_json(
        work / "parity.json",
        dict(
            parity,
            oracle_prompt_lp=reference["prompt_lp"],
            oracle_first=reference["first"],
        ),
    )
    evaluate(
        served,
        work,
        architecture=ARCHITECTURE,
        engine=engine,
        serving_source=[
            Path(__file__).with_name("qwen_slot_anchored.py"),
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
