"""The anchored slot pass: what it reads, how it routes and what it proposes."""

import importlib
from types import ModuleType, SimpleNamespace
import sys

import numpy as np
import pytest
import torch
from torch import nn


class TritonAttentionImpl:
    pass


class OtherAttentionImpl:
    pass


class Rows(nn.Module):
    """An output projection that returns the rows it was given."""

    def __init__(self):
        super().__init__()
        self.seen = None

    def forward(self, x):
        self.seen = x.clone()
        return x, None


class Tagged(nn.Module):
    """A projection whose every output element carries its tag; it records its input."""

    def __init__(self, tag, width, pair=False):
        super().__init__()
        self.tag, self.width, self.seen = tag, width, None
        # vLLM's packed projections return their output and an absent bias.
        self.pair = pair

    @property
    def out_features(self):
        return self.width

    def forward(self, x):
        self.seen = x.clone()
        out = x.new_full((x.shape[0], self.width), self.tag)
        return (out, None) if self.pair else out


class Pass(nn.Module):
    """A norm or MLP that returns its input; with a residual it returns both."""

    def forward(self, x, residual=None):
        return x if residual is None else (x, residual)


class Add(nn.Module):
    """A trained norm that adds its tag to every element; it records its input."""

    def __init__(self, tag):
        super().__init__()
        self.tag, self.seen = tag, None

    def forward(self, x):
        self.seen = x.clone()
        return x + self.tag


class Cut(nn.Module):
    """A frozen output projection: records its rows and returns HIDDEN of their channels."""

    def __init__(self):
        super().__init__()
        self.seen = None

    def forward(self, x):
        self.seen = x.clone()
        return x[:, :HIDDEN], None


class Rotary(nn.Module):
    def __init__(self):
        super().__init__()
        self.positions = None

    def forward(self, positions, q, k):
        self.positions = positions.tolist()
        return q, k


class Target(nn.Module):
    """What the serving class sees of vLLM's Qwen3."""

    def __init__(self, *, vllm_config, prefix=""):
        super().__init__()
        self.config = vllm_config.model_config.hf_config
        self.model = vllm_config.model
        self.logits = None

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        return "verified", input_ids, positions

    def compute_logits(self, hidden):
        self.logits = hidden.clone()
        scores = torch.zeros(len(hidden), 1000)
        scores[torch.arange(len(hidden)), hidden[:, 0].long() % 1000] = 1.0
        return scores


HEADS, KVHEADS, DIM, HIDDEN = 2, 1, 4, 5


def config(
    mask="causal", *, horizons=4, mode="qkv_sps", eager=True, seqs=1, dtype="auto",
    impl=TritonAttentionImpl, drafts=2, trainable="qkv",
):
    def attention():
        return SimpleNamespace(
            qkv_proj=Tagged(1.0, (HEADS + 2 * KVHEADS) * DIM, pair=True),
            q_size=HEADS * DIM,
            kv_size=KVHEADS * DIM,
            num_heads=HEADS,
            num_kv_heads=KVHEADS,
            head_dim=DIM,
            q_norm=nn.Identity(),
            k_norm=nn.Identity(),
            rotary_emb=Rotary(),
            attn=SimpleNamespace(
                kv_cache=torch.zeros(1), layer_name="layer-0", impl=impl(), kv_cache_dtype=dtype
            ),
            o_proj=Rows(),
        )

    layers = [
        SimpleNamespace(
            input_layernorm=Pass(),
            self_attn=attention(),
            post_attention_layernorm=Pass(),
            mlp=nn.Identity(),
        )
        for _ in range(2)
    ]
    return SimpleNamespace(
        model_config=SimpleNamespace(
            enforce_eager=eager,
            max_model_len=512,
            hf_config=SimpleNamespace(
                slot_mode=mode,
                sps_horizons=horizons,
                slot_mask=mask,
                slot_trainable=trainable,
                hidden_size=HIDDEN,
                max_position_embeddings=4096,
                rms_norm_eps=1e-6,
            ),
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=seqs),
        speculative_config=SimpleNamespace(num_speculative_tokens=drafts),
        model=SimpleNamespace(
            layers=layers,
            embed_input_ids=lambda ids: torch.full((1, HIDDEN), 7.0),
            norm=Pass(),
        ),
    )


@pytest.fixture
def serving(monkeypatch):
    """The serving module imported over stub vLLM pieces."""
    calls, checked, context = [], [], [None]

    def sps_prediction_attention(
        q, k, v, cache, table, positions, *, doc_starts=None,
        exclude_current=False, bidirectional=False,
    ):
        calls.append(
            dict(
                q=q.clone(),
                k=k.clone(),
                v=v.clone(),
                positions=positions.tolist(),
                exclude_current=exclude_current,
                bidirectional=bidirectional,
            )
        )
        # Each output row is its own index; a one-row call adds 100.
        return (
            torch.zeros_like(q)
            + torch.arange(q.shape[1])[None, :, None, None]
            + 100 * (q.shape[1] == 1)
        )

    kernel = ModuleType("vllm.v1.attention.ops.sps_prediction")
    kernel.sps_prediction_attention = sps_prediction_attention
    kernel.validate_sps_context = lambda *args: checked.append(args)
    qwen3 = ModuleType("vllm.model_executor.models.qwen3")
    qwen3.Qwen3ForCausalLM = Target
    qwen3_sps = ModuleType("vllm.model_executor.models.qwen3_sps")
    qwen3_sps.Qwen3SPSForCausalLM = Target
    triton = ModuleType("vllm.v1.attention.backends.triton_attn")
    triton.TritonAttentionMetadata = type("TritonAttentionMetadata", (), {})
    forward = ModuleType("vllm.forward_context")
    forward.get_forward_context = lambda: SimpleNamespace(attn_metadata=context[0])
    stubs = {
        name: ModuleType(name)
        for name in (
            "vllm",
            "vllm.model_executor",
            "vllm.model_executor.models",
            "vllm.v1",
            "vllm.v1.attention",
            "vllm.v1.attention.backends",
            "vllm.v1.attention.ops",
        )
    }
    stubs["vllm"].__path__ = []
    stubs.update(
        {
            "vllm.forward_context": forward,
            "vllm.model_executor.models.qwen3": qwen3,
            "vllm.model_executor.models.qwen3_sps": qwen3_sps,
            "vllm.v1.attention.backends.triton_attn": triton,
            "vllm.v1.attention.ops.sps_prediction": kernel,
        }
    )
    for name, stub in stubs.items():
        monkeypatch.setitem(sys.modules, name, stub)
    monkeypatch.delitem(sys.modules, "workloads.serving.qwen_slot_anchored", raising=False)
    module = importlib.import_module("workloads.serving.qwen_slot_anchored")
    return SimpleNamespace(module=module, calls=calls, checked=checked, context=context)


def build(serving, vllm_config):
    model = serving.module.AnchoredSlotQwen3ForCausalLM(vllm_config=vllm_config)
    with torch.no_grad():
        # Slot j enters with embedding j.
        model.sps_prediction_embeddings.copy_(torch.arange(4)[:, None].expand(4, HIDDEN))
    for index, projection in enumerate(model.slot_weights):
        model.slot_weights[index] = Tagged(2.0, projection.out_features)
        if model.twinned:
            model.model.layers[index].self_attn.o_proj = Cut()
            model.slot_o_proj[index] = Tagged(3.0, HIDDEN)
            model.slot_norms[index] = nn.ModuleList([Add(10.0), Add(20.0)])
    model.block_table = torch.tensor([[3, 1, 2]])
    return model


def tag(tensor, row):
    return float(tensor[0, row, 0, 0])


def first_layer(model):
    return model.model.layers[0].self_attn


def test_causal_pass_reads_before_the_anchor_and_cuts_its_group(serving):
    model = build(serving, config(mask="causal"))
    assert model.slot_drafts(9, 37, 3) == [1, 2, 3]
    assert serving.checked == [(512, 4, 4096)]
    # One call per layer.
    assert len(serving.calls) == len(model.model.layers)
    call = serving.calls[0]
    # The kernel is told the anchor's position only; it reads the cache before it.
    assert (call["positions"], call["exclude_current"], call["bidirectional"]) == (
        [37], True, False
    )
    assert call["q"].shape[1] == 4
    # The anchor row keeps the frozen projection and every slot row the trained one.
    assert tag(call["q"], 0) == tag(call["k"], 0) == tag(call["v"], 0) == 1.0
    for name in ("q", "k", "v"):
        assert {tag(call[name], row) for row in (1, 2, 3)} == {2.0}
    # The pass sees the anchor token and exactly `count` slot embeddings at the anchor's positions.
    assert first_layer(model).qkv_proj.seen[0].tolist() == [7.0] * HIDDEN
    assert model.slot_weights[0].seen.tolist() == [[0.0] * HIDDEN, [1.0] * HIDDEN, [2.0] * HIDDEN]
    assert first_layer(model).rotary_emb.positions == [37, 38, 39, 40]
    # Slots 1..count reach the head.
    assert model.logits[:, 0].tolist() == [1.0, 2.0, 3.0]


def test_bidirectional_pass_keeps_every_slot_and_redoes_the_anchor(serving):
    model = build(serving, config(mask="bidirectional"))
    assert model.slot_drafts(9, 37, 3) == [1, 2, 3]
    # Per layer: the block call, then the anchor's one-row call.
    assert len(serving.calls) == 2 * len(model.model.layers)
    block, anchor = serving.calls[:2]
    assert (block["positions"], block["exclude_current"], block["bidirectional"]) == (
        [37], True, True
    )
    assert (anchor["positions"], anchor["exclude_current"], anchor["bidirectional"]) == (
        [37], True, False
    )
    assert (block["q"].shape[1], anchor["q"].shape[1]) == (5, 1)
    assert first_layer(model).rotary_emb.positions == [37, 38, 39, 40, 41]
    assert model.slot_weights[0].seen.tolist() == [
        [float(value)] * HIDDEN for value in range(4)
    ]
    # The anchor row that leaves the block is the one-row call's.
    assert first_layer(model).o_proj.seen[:, 0].tolist() == [100.0, 1.0, 2.0, 3.0, 4.0]
    assert model.logits[:, 0].tolist() == [1.0, 2.0, 3.0]


def test_query_only_mode_keeps_frozen_keys_and_values_on_the_slots(serving):
    model = build(serving, config(mode="q_sps"))
    assert model.slot_drafts(9, 37, 2) == [1, 2]
    (call, *_) = serving.calls
    assert tag(call["q"], 1) == 2.0
    assert tag(call["k"], 1) == tag(call["v"], 1) == 1.0


@pytest.mark.parametrize("mask,slots", [("causal", 3), ("bidirectional", 4)])
def test_twinned_pass_sends_the_slot_rows_through_the_twins(serving, mask, slots):
    # A causal group is cut at its last read slot; a bidirectional one keeps every slot.
    model = build(serving, config(mask=mask, trainable="qkvon"))
    # The hidden that leaves a slot row carries the tag of its twin output projection.
    assert model.slot_drafts(9, 37, 3) == [3, 3, 3]
    call = serving.calls[0]
    # The anchor row keeps the frozen projection and norms, the slots the trained ones.
    assert tag(call["q"], 0) == tag(call["k"], 0) == tag(call["v"], 0) == 1.0
    for name, added in (("q", 10.0), ("k", 20.0), ("v", 0.0)):
        assert {tag(call[name], row) for row in range(1, slots + 1)} == {2.0 + added}
    assert model.slot_norms[0][0].seen.shape == (slots, HEADS, DIM)
    assert model.slot_norms[0][1].seen.shape == (slots, KVHEADS, DIM)
    # The attention output of the anchor row alone takes the frozen projection;
    # under the bidirectional mask that row is the redone one-row call.
    anchor = 100.0 if mask == "bidirectional" else 0.0
    assert first_layer(model).o_proj.seen[:, 0].tolist() == [anchor]
    assert model.slot_o_proj[0].seen[:, 0].tolist() == [
        float(row) for row in range(1, slots + 1)
    ]


def test_only_a_qkvon_export_builds_twins(serving):
    plain = build(serving, config())
    assert not plain.twinned and len(plain.slot_o_proj) == len(plain.slot_norms) == 0
    twin = build(serving, config(trainable="qkvon"))
    assert twin.twinned
    assert len(twin.slot_o_proj) == len(twin.slot_norms) == len(twin.model.layers)
    fresh = serving.module.AnchoredSlotQwen3ForCausalLM(
        vllm_config=config(trainable="qkvon")
    )
    assert [tuple(norm.weight.shape) for norm in fresh.slot_norms[0]] == [(DIM,), (DIM,)]


def test_loading_refuses_an_export_without_the_trained_tensors(serving, monkeypatch):
    # The generic loader reports what it loaded and leaves the rest untouched.
    monkeypatch.setattr(
        Target,
        "load_weights",
        lambda self, weights: {name for name, _ in weights},
        raising=False,
    )
    model = serving.module.AnchoredSlotQwen3ForCausalLM(
        vllm_config=config(trainable="qkvon")
    )
    layers = len(model.model.layers)
    twins = {
        *(f"slot_o_proj.{i}.weight" for i in range(layers)),
        *(f"slot_norms.{i}.{j}.weight" for i in range(layers) for j in (0, 1)),
    }
    tensors = twins | {
        *(f"slot_weights.{i}.weight" for i in range(layers)),
        "sps_prediction_embeddings",
    }
    assert model.load_weights(iter([(name, torch.zeros(1)) for name in sorted(tensors)])) == tensors
    with pytest.raises(ValueError, match="lacks the trained slot tensors"):
        model.load_weights(iter([(name, torch.zeros(1)) for name in sorted(tensors)[1:]]))
    # A qkv export lists no twins and loads into a qkv class.
    plain = serving.module.AnchoredSlotQwen3ForCausalLM(vllm_config=config())
    qkv = tensors - twins
    assert plain.load_weights(iter([(name, torch.zeros(1)) for name in sorted(qkv)])) == qkv


def test_constructor_refuses_what_the_pass_cannot_read(serving):
    for broken in (
        dict(eager=False), dict(seqs=2), dict(mode="dense"), dict(dtype="fp8"),
        dict(impl=OtherAttentionImpl), dict(trainable="dense"),
        dict(trainable="qkvon", mode="q_sps"),
    ):
        with pytest.raises(ValueError):
            serving.module.AnchoredSlotQwen3ForCausalLM(vllm_config=config(**broken))
    # Without an encoded context there is no cache to read.
    model = build(serving, config())
    model.block_table = None
    with pytest.raises(RuntimeError):
        model.slot_drafts(9, 37, 2)


def test_forward_snapshots_the_block_table_and_verifies_with_the_base(serving):
    model = build(serving, config())
    model.block_table = None
    assert model.forward(torch.tensor([9]), torch.tensor([37])) == (
        "verified", torch.tensor([9]), torch.tensor([37])
    )
    assert model.block_table is None
    metadata = serving.module.TritonAttentionMetadata()
    metadata.block_table = torch.tensor([[3, 1, 2]])
    serving.context[0] = {"layer-0": metadata}
    model.forward(torch.tensor([9]), torch.tensor([37]))
    assert torch.equal(model.block_table, metadata.block_table)
    assert model.block_table is not metadata.block_table


def test_proposer_anchors_the_pending_token(serving):
    proposer = serving.module.AnchoredSlotProposer(config(drafts=2))
    model = build(serving, config())
    seen = []
    model.slot_drafts = lambda token, position, count: seen.append((token, position, count)) or [4, 5]
    proposer.load_model(model)
    # The last sampled token is pending at the last position of the request.
    assert proposer.propose([[3, 4, 9]], np.array([38]), None) == [[4, 5]]
    assert seen == [(9, 37, 2)]
    assert proposer.propose([[]], np.array([38]), None) == [[]]
    assert len(seen) == 1
    with pytest.raises(ValueError):
        proposer.propose([[1], [2]], np.array([2, 2]), None)


def test_proposer_refuses_another_target_or_a_longer_draft(serving):
    module = serving.module
    model = build(serving, config())
    with pytest.raises(ValueError):
        module.AnchoredSlotProposer(config()).load_model(SimpleNamespace())
    with pytest.raises(ValueError):
        module.AnchoredSlotProposer(config(drafts=4)).load_model(model)
    with pytest.raises(ValueError):
        module.AnchoredSlotProposer(config(seqs=2))
    with pytest.raises(RuntimeError):
        module.AnchoredSlotProposer(config()).propose([[1]], np.array([2]), None)


def test_single_horizon_class_refuses_speculative_decoding(serving, monkeypatch):
    monkeypatch.delitem(sys.modules, "workloads.serving.qwen_slot", raising=False)
    module = importlib.import_module("workloads.serving.qwen_slot")
    plain = config(mask="causal")
    plain.speculative_config = None
    model = module.SlotQwen3ForCausalLM(vllm_config=plain)
    # Its slot rows still go through the trained projection.
    assert len(first_layer(model).qkv_proj._forward_hooks) == 1
    with pytest.raises(ValueError, match="retired"):
        module.SlotQwen3ForCausalLM(vllm_config=config())
