"""Corpus packing, slots-only checkpoints and launch contracts of the Orthrus-recipe family."""

import contextlib
from collections import Counter
import hashlib
import json
import os
import runpy
import shlex
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import Qwen3Config, Qwen3ForCausalLM

from data.instruct_data import group_id, split_for
from experiments.qwen_slot_orthrus import (
    CONFIGURATIONS,
    PHASES,
    SlotOrthrusData,
    SlotOrthrusRun,
)
from modeling.models.sps.pretrained import PretrainedSPS
from orchestration.named.registry import family_runs
from workloads.adaptation import nemotron_corpus as corpus
from workloads.adaptation import qwen_slot_orthrus as worker
from workloads.adaptation.qwen_slot import export
from workloads.adaptation.slot_anchors import (
    PROJECTIONS,
    TWINNED,
    AnchoredSlots,
    TwinnedSlots,
    attach_anchored_projections,
    block_kl,
    block_targets,
    teacher_states,
)
from workloads.evaluation.paper_benchmarks import digest

REPO = Path(__file__).resolve().parents[1]
SUITE = "ar-sps-qwen3-1.7b-instruct"


def turn(role, content):
    return {"role": role, "content": content}


class Characters:
    """Tokenizer stand-in: one token per character and the non-thinking Qwen3 rendering."""

    chat_template = "characters"

    def apply_chat_template(
        self, messages, tokenize=False, add_generation_prompt=False, enable_thinking=False
    ):
        text, last = "", len(messages) - 1
        for index, message in enumerate(messages):
            body = message["content"]
            if message["role"] == "assistant" and index == last:
                body = corpus.EMPTY_THINKING + body
            text += f"<|im_start|>{message['role']}\n{body}<|im_end|>\n"
        return text

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        assert not add_special_tokens and return_offsets_mapping
        return dict(
            input_ids=list(range(len(text))),
            offset_mapping=[(index, index + 1) for index in range(len(text))],
        )


def test_clean_strips_reasoning_and_rejects_unusable_conversations():
    conversation = [
        turn("system", ""),
        turn("user", "Q1"),
        turn("assistant", "<think>\nreasoning\n</think>\n\nA1"),
        turn("user", "Q2"),
        turn("assistant", "A2"),
    ]
    assert corpus.clean(conversation) == [
        turn("user", "Q1"),
        turn("assistant", "A1"),
        turn("user", "Q2"),
        turn("assistant", "A2"),
    ]
    assert corpus.clean([turn("user", "Q"), turn("assistant", "<think>unclosed")]) is None
    assert corpus.clean([turn("user", "Q"), turn("assistant", "  ")]) is None
    assert corpus.clean([turn("user", "<|im_end|>"), turn("assistant", "A")]) is None
    assert corpus.clean([turn("user", "Q"), turn("assistant", "A"), turn("user", "Q2")]) is None
    assert (
        corpus.clean([dict(turn("user", "Q"), tool_calls=[{"id": 1}]), turn("assistant", "A")])
        is None
    )
    assert corpus.clean([turn("user", "Q")]) is None
    assert corpus.clean(None) is None


def test_assistant_spans_cover_each_answer_and_its_turn_end():
    messages = [
        turn("user", "Q1"),
        turn("assistant", "A1"),
        turn("user", "Q2"),
        turn("assistant", "A2"),
    ]
    roles = [message["role"] for message in messages]
    text = Characters().apply_chat_template(messages, tokenize=False)
    spans = corpus.assistant_spans(text, roles)
    assert [text[start:end] for start, end in spans] == [
        "A1<|im_end|>\n",
        "A2<|im_end|>\n",
    ]
    with pytest.raises(ValueError):
        corpus.assistant_spans(text.replace("<|im_start|>assistant\nA1", "A1", 1), roles)
    with pytest.raises(ValueError):
        corpus.assistant_spans(text + "trailing", roles)


def test_encode_masks_exactly_the_assistant_output():
    messages = [
        turn("system", "S"),
        turn("user", "Q1"),
        turn("assistant", "A1"),
        turn("user", "Q2"),
        turn("assistant", "A2"),
    ]
    ids, mask = corpus.encode(Characters(), messages)
    text = Characters().apply_chat_template(messages, tokenize=False)
    assert ids.tolist() == list(range(len(text))) and len(mask) == len(ids)
    assert "".join(text[index] for index, value in enumerate(mask) if value) == (
        "A1<|im_end|>\nA2<|im_end|>\n"
    )


@pytest.mark.skipif(
    not (SlotOrthrusData().snapshot / "tokenizer_config.json").is_file(),
    reason="Qwen3-1.7B snapshot is not cached",
)
def test_encode_with_the_qwen3_tokenizer_masks_answers_only():
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(SlotOrthrusData().snapshot)
    messages = corpus.clean(
        [
            turn("user", "What is 2 + 2?"),
            turn("assistant", "<think>\nIt is 4.\n</think>\n\nThe answer is 4."),
            turn("user", "Thanks!"),
            turn("assistant", "<think>\n\n</think>\nYou are welcome."),
        ]
    )
    ids, mask = corpus.encode(tokenizer, messages)
    assert len(ids) == len(mask) and 0 < int(mask.sum()) < len(mask)
    assert tokenizer.decode(ids[mask == 1]) == (
        "The answer is 4.<|im_end|>\nYou are welcome.<|im_end|>\n"
    )
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, enable_thinking=False)
    assert tokenizer.decode(ids) == rendered
    # A training row continues exactly the prompt the non-thinking server would hand out.
    prompt = tokenizer.apply_chat_template(
        messages[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    assert rendered.startswith(prompt)


def test_select_keeps_the_lowest_hashes_and_counts_rejections():
    def item(uuid, prompt):
        return uuid, [turn("user", prompt), turn("assistant", "A")]

    unique = [item(f"id{index}", f"Q{index}") for index in range(40)]
    repeated = item("again", "Q1")
    items = unique + [repeated, ("bad", [turn("user", "Q"), turn("user", "Q")])]
    chosen, rejected = corpus.select(iter(items), 5, "salt")
    valid = unique + [repeated]
    expected = sorted(
        valid,
        key=lambda entry: hashlib.sha256(("salt" + entry[0]).encode()).hexdigest(),
    )
    assert [entry.uuid for entry in chosen] == [entry[0] for entry in expected[:5]]
    # A repeated prompt is another answer to sample, and answers to one prompt
    # share a split, so a held-out prompt never appears in training.
    assert "again" in [entry.uuid for entry in corpus.select(iter(items), 41, "salt")[0]]
    first = next(entry for entry in unique if entry[0] == "id1")
    assert group_id(repeated[1]) == group_id(first[1])
    assert split_for(group_id(repeated[1]), "split", 0.98, 0.99) == split_for(
        group_id(first[1]), "split", 0.98, 0.99
    )
    assert rejected == {"unsupported": 1, "beyond_limit": 36}
    assert len(chosen) + sum(rejected.values()) == len(items)


def test_balanced_stream_spreads_domains_by_their_token_share():
    streams = [
        [(np.arange(10, dtype=np.uint32) + 100 * domain, None)] * (4 - domain)
        for domain in range(3)
    ]
    order = [int(ids[0]) // 100 for ids, _ in corpus.balanced(streams)]
    assert sorted(order) == [0, 0, 0, 0, 1, 1, 1, 2, 2]
    assert sorted(order[:3]) == [0, 1, 2]


def stream():
    return [
        (np.arange(6, dtype=np.uint32), np.array([0, 0, 1, 1, 1, 0], dtype=np.uint8)),
        (np.arange(6, 14, dtype=np.uint32), np.ones(8, dtype=np.uint8)),
    ]


def test_pack_cuts_rows_with_aligned_masks():
    rows = corpus.pack(stream(), 4, 10)
    assert len(rows) == 3
    tokens = np.concatenate([np.frombuffer(row[0], dtype=np.uint32) for row in rows])
    masks = np.concatenate([np.frombuffer(row[1], dtype=np.uint8) for row in rows])
    assert tokens.tolist() == list(range(12))
    assert masks.tolist() == [0, 0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1]
    assert len(corpus.pack(stream(), 4, 2)) == 2
    assert corpus.pack(stream(), 100, 10) == []
    with pytest.raises(ValueError):
        corpus.pack(stream() + [(np.arange(3, dtype=np.uint32), np.ones(2, dtype=np.uint8))], 4, 10)


def test_write_rows_round_trip(tmp_path):
    rows = [
        (np.arange(5, dtype=np.uint32).tobytes(), bytes([0, 1, 1, 0, 1])),
        (np.arange(5, 8, dtype=np.uint32).tobytes(), bytes([1, 0, 1])),
    ]
    assert corpus.write_rows(tmp_path / "tokens.bin", rows, 0, np.uint32) == 8
    assert corpus.write_rows(tmp_path / "mask.bin", rows, 1, np.uint8) == 8
    assert np.fromfile(tmp_path / "tokens.bin", dtype=np.uint32).tolist() == list(range(8))
    assert np.fromfile(tmp_path / "mask.bin", dtype=np.uint8).tolist() == [0, 1, 1, 0, 1, 1, 0, 1]


def tiny_run(**changes):
    return replace(
        SlotOrthrusRun("distinct_causal", "short", 1, 2, ("probe",)),
        horizons=3,
        anchors=4,
        context=16,
        chunk=8,
        **changes,
    )


def tiny_model(horizons=3, seed=7, trainable="qkv"):
    torch.manual_seed(seed)
    cfg = Qwen3Config(
        vocab_size=31,
        hidden_size=24,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=6,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=128,
        attention_dropout=0.0,
        tie_word_embeddings=True,
    )
    cfg._attn_implementation = "sdpa"
    sps = PretrainedSPS(Qwen3ForCausalLM(cfg)).eval()
    attach_anchored_projections(sps, TWINNED if trainable == "qkvon" else PROJECTIONS)
    slots = TwinnedSlots if trainable == "qkvon" else AnchoredSlots
    return slots(sps, horizons, "distinct", "causal").eval()


def step(model, run):
    """One KL update on an all-assistant sequence; returns its optimizer."""
    ids = torch.arange(1, 13)[None]
    anchors = torch.arange(4)[None]
    teacher, valid = block_targets(ids, torch.ones_like(ids), anchors, run.horizons)
    real, slots = model(ids, anchors)
    loss, _ = block_kl(
        slots, teacher_states(real, teacher), model.backbone.lm_head.weight, valid, run.chunk
    )
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=run.lr, betas=(0.9, 0.95)
    )
    (loss / 32).backward()
    optimizer.step()
    return optimizer


def test_slots_only_checkpoint_round_trip(tmp_path):
    run = tiny_run()
    model = tiny_model()
    optimizer = step(model, run)
    path = tmp_path / "latest.pt"
    worker.save(path, model, optimizer, 1, run)
    names = dict(model.named_parameters())
    state = torch.load(path, map_location="cpu", weights_only=True)
    assert set(state["trainable"]) == {n for n, p in names.items() if p.requires_grad}
    assert all(".slot." in name or name == "embeddings" for name in state["trainable"])
    fresh = tiny_model(seed=99)
    restored = torch.optim.AdamW(
        [p for p in fresh.parameters() if p.requires_grad], lr=run.lr, betas=(0.9, 0.95)
    )
    assert worker.restore(path, fresh, restored, run) == 1
    after = dict(fresh.named_parameters())
    for name, value in state["trainable"].items():
        assert torch.equal(after[name].detach(), value), name
        assert torch.equal(
            restored.state[after[name]]["exp_avg"], optimizer.state[names[name]]["exp_avg"]
        ), name
    assert restored.state_dict()["param_groups"][0]["lr"] == run.lr
    with pytest.raises(RuntimeError):
        worker.restore(path, fresh, restored, replace(run, lr=1e-3))


def test_verify_data_checks_every_digest(tmp_path, monkeypatch):
    monkeypatch.setattr(SlotOrthrusRun, "root", tmp_path)
    (tmp_path / "data").mkdir()
    for name in worker.DATA_FILES:
        (tmp_path / "data" / f"{name}.bin").write_bytes(b"corpus")
    good = replace(
        tiny_run(), data_sha=tuple(digest(tmp_path / "data" / f"{n}.bin") for n in worker.DATA_FILES)
    )
    worker.verify_data(good)
    with pytest.raises(RuntimeError):
        worker.verify_data(replace(good, data_sha=()))
    with pytest.raises(ValueError):
        worker.verify_data(replace(good, data_sha=good.data_sha[:-1] + ("0" * 64,)))


def test_corpus_reshapes_tokens_and_masks_into_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(SlotOrthrusRun, "root", tmp_path)
    (tmp_path / "data").mkdir()
    np.arange(10, dtype=np.uint32).tofile(tmp_path / "data" / "train.bin")
    np.arange(10, dtype=np.uint8).tofile(tmp_path / "data" / "train.mask.bin")
    rows, assistant = worker.corpus(replace(tiny_run(), context=5), "train")
    assert rows.shape == (2, 5) and rows[1].tolist() == [5, 6, 7, 8, 9]
    assert assistant[0].tolist() == list(range(5))
    with pytest.raises(ValueError):
        worker.corpus(replace(tiny_run(), context=4), "train")


def test_microbatch_anchors_only_where_the_next_token_is_assistant():
    run = tiny_run()
    tokens = np.arange(24, dtype=np.uint32).reshape(2, 12)
    assistant = np.array([[0, 0, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1]] * 2, dtype=np.uint8)
    row, anchors, teacher, valid = worker.microbatch(tokens, assistant, 0, run, torch.device("cpu"))
    assert row.tolist() == [list(range(12))] and anchors.shape == (1, 4)
    assert assistant[0, anchors[0] + 1].all()
    expected_teacher, expected_valid = block_targets(
        row, torch.tensor(assistant.astype("int64"))[:1], anchors, run.horizons
    )
    assert torch.equal(teacher, expected_teacher) and torch.equal(valid, expected_valid)
    again = worker.microbatch(tokens, assistant, 0, run, torch.device("cpu"))
    other = worker.microbatch(tokens, assistant, 1, run, torch.device("cpu"))
    wrapped = worker.microbatch(tokens, assistant, 2, run, torch.device("cpu"))
    # The second pass over the corpus reads the same rows with fresh anchors.
    assert torch.equal(again[1], anchors) and not torch.equal(other[1], anchors)
    assert torch.equal(wrapped[0], row) and not torch.equal(wrapped[1], anchors)


def test_identity_follows_the_training_inputs_only():
    run = SlotOrthrusRun("shared_causal", "short", 8, 300, ("probe",))
    assert worker.identity(run) == worker.identity(
        replace(run, phase="train", timeout_hours=1.0, interval=5)
    )
    assert worker.identity(run) != worker.identity(replace(run, backend="sdpa"))
    assert worker.identity(run) != worker.identity(replace(run, data_sha=("a",) * 6))
    assert worker.identity(run) != worker.identity(replace(run, config="shared_bidirectional"))
    assert worker.identity(run) != worker.identity(replace(run, config="qkvon_shared_causal"))
    # The checkpoints of the qkv cells, written before the twin cells, must keep
    # resuming: the trainable set follows from the cell and stays out of the identity.
    assert "trainable" not in worker.identity(run)


def test_restore_refuses_a_checkpoint_of_another_trainable_set(tmp_path):
    run, model = tiny_run(), tiny_model()
    path = tmp_path / "latest.pt"
    worker.save(path, model, step(model, run), 1, run)
    state = torch.load(path, map_location="cpu", weights_only=True)
    del state["trainable"]["embeddings"]
    torch.save(state, path)
    restored = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=run.lr, betas=(0.9, 0.95)
    )
    with pytest.raises(RuntimeError, match="provenance"):
        worker.restore(path, model, restored, run)


def test_twinned_checkpoint_round_trip_refuses_a_qkv_checkpoint(tmp_path):
    run = tiny_run(config="qkvon_distinct_causal")
    model = tiny_model(trainable="qkvon")
    worker.check_trainable(model)
    optimizer = step(model, run)
    path = tmp_path / "latest.pt"
    worker.save(path, model, optimizer, 1, run)
    state = torch.load(path, map_location="cpu", weights_only=True)
    assert len(state["trainable"]) == 1 + 2 * len(TWINNED)
    assert {name.split(".")[-3] for name in state["trainable"] if name != "embeddings"} == set(
        TWINNED
    )
    fresh = tiny_model(seed=99, trainable="qkvon")
    restored = torch.optim.AdamW(
        [p for p in fresh.parameters() if p.requires_grad], lr=run.lr, betas=(0.9, 0.95)
    )
    assert worker.restore(path, fresh, restored, run) == 1
    after = dict(fresh.named_parameters())
    for name, value in state["trainable"].items():
        assert torch.equal(after[name].detach(), value), name
    # A qkv cell has another identity and other parameters.
    with pytest.raises(RuntimeError):
        worker.restore(path, tiny_model(), restored, tiny_run())


def test_export_carries_the_twins_of_a_qkvon_cell_only(tmp_path, monkeypatch):
    snapshot = tmp_path / "snapshots" / "single"
    snapshot.mkdir(parents=True)
    save_file({"a": torch.zeros(2, 2)}, snapshot / "model.safetensors")
    (snapshot / "config.json").write_text('{"model_type": "qwen3"}')
    monkeypatch.setattr(SlotOrthrusRun, "snapshot", property(lambda self: snapshot))
    model = tiny_model(trainable="qkvon")
    export(
        model, tiny_run(config="qkvon_distinct_causal"), tmp_path / "twinned",
        embeddings=model.embeddings, sps_horizons=3,
    )
    tensors = load_file(tmp_path / "twinned" / "slot.safetensors")
    shared = {"sps_prediction_embeddings", *(f"slot_weights.{i}.weight" for i in range(2))}
    twins = {
        f"{kind}.{layer}.{part}weight"
        for layer in range(2)
        for kind, part in (("slot_o_proj", ""), ("slot_norms", "0."), ("slot_norms", "1."))
    }
    assert set(tensors) == shared | twins
    index = json.loads((tmp_path / "twinned" / "model.safetensors.index.json").read_text())
    assert set(index["weight_map"]) == {"a"} | shared | twins
    config = json.loads((tmp_path / "twinned" / "config.json").read_text())
    assert config["slot_trainable"] == "qkvon"
    # The twins are the trained weights.
    attention = model.backbone.model.layers[1].self_attn
    assert torch.equal(tensors["slot_o_proj.1.weight"], attention.o_proj.slot.weight.bfloat16())
    assert torch.equal(tensors["slot_norms.1.1.weight"], attention.k_norm.slot.weight.bfloat16())
    plain = tmp_path / "plain"
    model = tiny_model()
    export(model, tiny_run(), plain, embeddings=model.embeddings, sps_horizons=3)
    assert set(load_file(plain / "slot.safetensors")) == shared
    assert json.loads((plain / "config.json").read_text())["slot_trainable"] == "qkv"


def test_export_writes_a_merged_index_for_a_sharded_snapshot(tmp_path, monkeypatch):
    snapshot = tmp_path / "snapshots" / "abc"
    snapshot.mkdir(parents=True)
    (snapshot / "model-00001-of-00002.safetensors").write_bytes(b"shard")
    (snapshot / "model-00002-of-00002.safetensors").write_bytes(b"shard")
    (snapshot / "config.json").write_text('{"model_type": "qwen3"}')
    (snapshot / "merges.txt").write_text("mergeable")
    (snapshot / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "model-00001-of-00002.safetensors"}})
    )
    monkeypatch.setattr(SlotOrthrusRun, "snapshot", property(lambda self: snapshot))
    model = tiny_model()
    for _ in range(2):
        export(model, tiny_run(), tmp_path / "model", embeddings=model.embeddings, sps_horizons=3)
    index = json.loads((tmp_path / "model" / "model.safetensors.index.json").read_text())
    assert index["weight_map"]["a"] == "model-00001-of-00002.safetensors"
    assert set(index["weight_map"]) == {"a", "sps_prediction_embeddings", *(
        f"slot_weights.{layer}.weight" for layer in range(2)
    )}
    assert not (tmp_path / "model" / "model.safetensors.index.json").is_symlink()
    assert load_file(tmp_path / "model" / "slot.safetensors")["sps_prediction_embeddings"].shape == (
        3,
        24,
    )
    # Anything but the merged weight map found in the export is an error, not kept.
    link = tmp_path / "model" / "merges.txt"
    assert link.resolve() == snapshot / "merges.txt"
    link.unlink()
    link.symlink_to(snapshot / "config.json")
    with pytest.raises(FileExistsError):
        export(model, tiny_run(), tmp_path / "model", embeddings=model.embeddings, sps_horizons=3)
    link.unlink()
    link.write_text("stray")
    with pytest.raises(FileExistsError):
        export(model, tiny_run(), tmp_path / "model", embeddings=model.embeddings, sps_horizons=3)
    link.unlink()
    (tmp_path / "model" / "unrelated.bin").write_text("x")
    with pytest.raises(FileExistsError):
        export(model, tiny_run(), tmp_path / "model", embeddings=model.embeddings, sps_horizons=3)


def test_export_maps_a_single_file_snapshot(tmp_path, monkeypatch):
    snapshot = tmp_path / "snapshots" / "single"
    snapshot.mkdir(parents=True)
    save_file({"a": torch.zeros(2, 2)}, snapshot / "model.safetensors")
    (snapshot / "config.json").write_text('{"model_type": "qwen3"}')
    monkeypatch.setattr(SlotOrthrusRun, "snapshot", property(lambda self: snapshot))
    model = tiny_model()
    export(model, tiny_run(), tmp_path / "model", embeddings=model.embeddings, sps_horizons=3)
    index = json.loads((tmp_path / "model" / "model.safetensors.index.json").read_text())
    assert index["weight_map"]["a"] == "model.safetensors"
    assert set(index["weight_map"]) == {"a", "sps_prediction_embeddings", *(
        f"slot_weights.{layer}.weight" for layer in range(2)
    )}
    assert all(
        index["weight_map"][name] == "slot.safetensors"
        for name in index["weight_map"]
        if name != "a"
    )


def test_reserve_holds_only_train_conversations(monkeypatch):
    data = replace(SlotOrthrusData(), limits=(2, 1, 1))
    splits = dict(a="train", b="val", c="test")
    monkeypatch.setattr(corpus, "split_for", lambda group, *args: splits[group])

    def item(uuid, group):
        return corpus.Selected(0, 0, uuid, [turn("user", group), turn("assistant", "A")], group)

    chosen = {
        "chat": [item("c1", "a"), item("c2", "b"), item("c3", "a"), item("c4", "c"), item("c5", "b")],
        "math": [item("m1", "b"), item("m2", "a")],
        "code": [item("k1", "a"), item("k2", "b")],
    }
    order = [entry for domain in corpus.DOMAINS for entry in chosen[domain]]
    tag = {entry.uuid: number for number, entry in enumerate(order, 1)}
    encoded = [
        None if entry.uuid == "m1" else (np.array([tag[entry.uuid]], dtype=np.uint32), np.ones(1, dtype=np.uint8))
        for entry in order
    ]
    pools, reserve = corpus.partition(data, chosen, encoded)
    sizes = {split: {d: len(rows) for d, rows in by.items()} for split, by in pools.items()}
    assert sizes == {
        "train": {"chat": 1, "math": 0, "code": 1},
        "val": {"chat": 1, "math": 0, "code": 0},
        "test": {"chat": 0, "math": 0, "code": 0},
    }
    # c3 and m2 are train rows beyond their limit; held-out rows beyond a limit are dropped.
    assert sorted(int(ids[0]) for ids, _ in reserve) == sorted([tag["c3"], tag["m2"]])


def test_batch_rows_cover_the_global_batch_once_across_nodes():
    run = replace(tiny_run(), batch=128)
    seen = [row for rank in range(32) for row in worker.batch_rows(run, 3, rank, 32)]
    assert sorted(seen) == list(range(3 * 128, 4 * 128))
    # Ranks that share a local rank on different nodes must still read different rows.
    for local in range(4):
        assert len({worker.batch_rows(run, 3, rank, 32)[0] for rank in range(local, 32, 4)}) == 8


def test_local_rank_zero_on_a_later_node_is_not_the_global_rank_zero(monkeypatch):
    from orchestration.named import mpi_publication

    env = mpi_publication.mpi_environment(
        dict(
            SPS_MPI_NODES="8",
            SPS_MPI_GPUS_PER_NODE="4",
            OMPI_COMM_WORLD_SIZE="32",
            OMPI_COMM_WORLD_RANK="20",
            OMPI_COMM_WORLD_LOCAL_RANK="0",
            PMIX_HOSTNAME="lm-mpi-job-abc-worker-5",
        )
    )
    for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE"):
        monkeypatch.setenv(key, env[key])
    rank, local, world = worker.roles()
    # This process selects device zero like the true rank zero, but neither
    # shards the batch like it nor writes results.
    assert (rank, local, world) == (20, 0, 32)
    assert rank != 0 and worker.batch_rows(replace(tiny_run(), batch=128), 0, rank, world) == [
        20 + 32 * index for index in range(4)
    ]


def test_family_lists_prepare_and_three_phases_per_configuration():
    runs = family_runs("qwen-slot-orthrus")
    assert sorted(runs) == [("data", "prepare")] + sorted(
        (config, phase.name) for config in CONFIGURATIONS for phase in PHASES
    )
    assert all((REPO / run.script).is_file() for run in runs.values())
    assert set(CONFIGURATIONS.values()) == {
        (embeddings, mask, trainable)
        for trainable in ("qkv", "qkvon")
        for embeddings, mask in (
            ("distinct", "causal"),
            ("shared", "causal"),
            ("shared", "bidirectional"),
            ("distinct", "bidirectional"),
        )
    }
    full = SlotOrthrusRun("distinct_bidirectional", "train", 16, 7374, (), nodes=4)
    assert (full.embeddings, full.mask, full.trainable) == ("distinct", "bidirectional", "qkv")
    # A `qkvon` cell mirrors a `qkv` cell and adds the trainable set of Orthrus.
    twin = SlotOrthrusRun("qkvon_distinct_bidirectional", "train", 16, 7374, (), nodes=4)
    assert (twin.embeddings, twin.mask, twin.trainable) == ("distinct", "bidirectional", "qkvon")
    runs = [run for run in SlotOrthrusRun.experiment_configs() if isinstance(run, SlotOrthrusRun)]
    assert {run.name: run.trainable for run in runs} == {
        name: values[2] for name, values in CONFIGURATIONS.items()
    }
    assert full.dependencies == ()
    assert SlotOrthrusData().train_rows * SlotOrthrusData().context == 966_557_696
    assert list(SlotOrthrusData().limits) == [200_000, 200_000, 175_000]
    assert Counter(name.split("/")[1].split("-")[0] for name in SlotOrthrusData().files) == {
        "chat": 12,
        "math": 2,
        "code": 2,
    }
    configs = SlotOrthrusRun.experiment_configs()
    assert {run.name for run in configs} == {"data", *CONFIGURATIONS}
    table = {(run.name, run.phase): run for run in configs if run.name == "distinct_causal"}
    # The full run validates and checkpoints every 1000 steps and is gated on a
    # probe repeated into a fresh output on the current code. The probe ran on
    # 8 instances of 4 GPUs, the full run takes 4, the short run one node.
    assert (table["distinct_causal", "train"].interval, table["distinct_causal", "short"].interval) == (
        1000,
        50,
    )
    assert table["distinct_causal", "probe"].output.name == "probe-r3"
    assert table["distinct_causal", "probe"].interval == 50
    assert [(table["distinct_causal", phase].nodes, table["distinct_causal", phase].gpus) for phase in ("probe", "short", "train")] == [
        (8, 32),
        (1, 8),
        (4, 16),
    ]
    assert table["distinct_causal", "train"].output.name == "train"
    assert table["distinct_causal", "short"].output.name == "short"


def preview(*args, env=None):
    out = subprocess.check_output(
        [sys.executable, *args], text=True, env=env, cwd=REPO, stderr=subprocess.DEVNULL
    )
    return json.loads(out[out.index("{") :])


@pytest.mark.parametrize(
    "name,phase,instance,nodes",
    [
        ("data", "prepare", "a100.1gpu", 1),
        ("distinct_causal", "probe", "a100.4gpu", 8),
        ("shared_causal", "short", "a100.8gpu", 1),
        ("shared_bidirectional", "train", "a100.4gpu", 4),
        ("distinct_bidirectional", "train", "a100.4gpu", 4),
    ],
)
def test_native_preview_matches_the_named_launcher(name, phase, instance, nodes):
    native = preview(
        "scripts/adaptation/qwen_slot_orthrus.py",
        name,
        phase,
        "--dry",
        env=dict(os.environ, SPS_EXPERIMENT_SUITE=SUITE),
    )
    named = preview(
        "scripts/run_train_jobs.py",
        "--experiment",
        f"qwen-slot-orthrus/{name}",
        "--phase",
        phase,
        "--dry",
    )
    assert native == named
    payload = native["payload"]
    assert payload["instance_type"] == instance
    assert payload["env_variables"]["HF_HUB_DISABLE_XET"] == "1"
    outputs = {(run.name, run.phase): run.output for run in SlotOrthrusRun.experiment_configs()}
    assert native["output_dir"] == str(outputs[name, phase])
    command = shlex.split(shlex.split(payload["script"])[-1])
    worker_args = command[command.index("scripts/adaptation/qwen_slot_orthrus.py") + 1 :]
    if phase == "prepare":
        assert worker_args == [name, phase, "--worker", "prepare"]
    else:
        assert worker_args == [name, phase, "--worker", "train"]
    if nodes > 1:
        # One MPI process per GPU on every node; the wrapper provides the rendezvous.
        assert (payload["n_workers"], payload["processes_per_worker"]) == (nodes, 4)
        assert payload["env_variables"]["SPS_MPI_NODES"] == str(nodes)
        assert payload["env_variables"]["SPS_MPI_GPUS_PER_NODE"] == "4"
        assert "torch.distributed.run" not in payload["script"]
    else:
        assert (payload["n_workers"], payload["processes_per_worker"]) == (1, 1)
        assert "SPS_MPI_NODES" not in payload["env_variables"]
        if phase != "prepare":
            assert "--nproc-per-node=8" in command


def test_full_run_launches_only_for_the_reviewed_configuration(tmp_path, monkeypatch):
    from orchestration import mlspace_launch as jobs

    monkeypatch.setattr(SlotOrthrusRun, "root", tmp_path)
    monkeypatch.setenv("SPS_EXPERIMENT_SUITE", SUITE)
    table = {(run.name, run.phase): run for run in SlotOrthrusRun.experiment_configs()}
    (tmp_path / "data").mkdir(parents=True)
    (tmp_path / "data" / "manifest.json").write_text("{}")

    class Submitted(Exception):
        pass

    def submit(*args, **kwargs):
        raise Submitted

    monkeypatch.setattr(jobs, "submission_lock", contextlib.nullcontext)
    monkeypatch.setattr(jobs.SubmissionBatch, "submit", submit)

    def launch(config):
        monkeypatch.setattr(sys, "argv", ["qwen_slot_orthrus.py", config, "train"])
        with pytest.raises((RuntimeError, Submitted)) as caught:
            runpy.run_path(
                str(REPO / "scripts/adaptation/qwen_slot_orthrus.py"), run_name="__main__"
            )
        return caught.value

    # A full run needs neither its own probe nor its own short run: one multi-node
    # probe of the current code covers the family, from any configuration.
    assert table["distinct_bidirectional", "train"].dependencies == ()
    assert "probe.json" in str(launch("distinct_bidirectional"))
    probe = table["distinct_causal", "probe"].output
    assert probe.name == "probe-r3"
    probe.mkdir(parents=True)
    (probe / "probe.json").write_text("{}")
    # Marker files alone do not clear the run: the corpus digests must be in code.
    original = SlotOrthrusRun.experiment_configs
    unrecorded = classmethod(
        lambda cls: [
            replace(run, data_sha=()) if isinstance(run, SlotOrthrusRun) else run
            for run in original()
        ]
    )
    monkeypatch.setattr(SlotOrthrusRun, "experiment_configs", unrecorded)
    assert "data_sha" in str(launch("distinct_bidirectional"))
    monkeypatch.setattr(SlotOrthrusRun, "experiment_configs", original)
    assert "selection.json" in str(launch("distinct_bidirectional"))
    (tmp_path / "selection.json").write_text(json.dumps({"configs": ["distinct_causal"]}))
    assert "selection.json" in str(launch("distinct_bidirectional"))
    (tmp_path / "selection.json").write_text(
        json.dumps({"configs": ["distinct_causal", "distinct_bidirectional"]})
    )
    assert isinstance(launch("distinct_bidirectional"), Submitted)
