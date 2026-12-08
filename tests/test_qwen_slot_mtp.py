"""Width-generalized slot projections and staged MTP adaptation contracts."""

from copy import deepcopy

import numpy as np
import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from modeling.models.sps.pretrained import PretrainedSPS
from modeling.models.sps.slot import SlotProjection, attach_slot_projections
from workloads.adaptation.qwen_slot_mtp import labels_for
from workloads.serving.vllm_sps_model import QwenSPSMTP, horizon_targets


def tiny(head_dim=8, mode="q_sps"):
    torch.manual_seed(7)
    cfg = Qwen3Config(
        vocab_size=31,
        hidden_size=24,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=6,
        num_key_value_heads=2,
        head_dim=head_dim,
        max_position_embeddings=128,
        attention_dropout=0.0,
        # Matches the pinned Qwen3-1.7B-Base, where lm_head is tied and the
        # trainable check must not rely on state_dict parameter names.
        tie_word_embeddings=True,
    )
    cfg._attn_implementation = "sdpa"
    sps = PretrainedSPS(Qwen3ForCausalLM(cfg)).eval()
    attach_slot_projections(sps, mode, width=5)
    return sps, QwenSPSMTP(sps, 4).eval()


def test_width_generalization_routes_real_and_slot_positions():
    torch.manual_seed(4)
    linear = torch.nn.Linear(5, 3)
    wide = SlotProjection(linear, width=4)
    narrow = SlotProjection(deepcopy(linear), width=2)
    x = torch.randn(2, 8, 5)
    real = x[:, [0, 4]]
    slot = x[:, [1, 2, 3, 5, 6, 7]]
    assert torch.equal(wide(x)[:, [0, 4]], linear(real))
    assert torch.equal(wide(x)[:, [1, 2, 3, 5, 6, 7]], wide.slot(slot))
    interleaved = torch.cat(
        (real[:, 0:1], slot[:, 0:1], real[:, 1:2], slot[:, 3:4]), dim=1
    )
    assert torch.equal(narrow(interleaved), wide(x)[:, [0, 1, 4, 5]])


def test_width_generalized_first_slot_matches_width_two_parent():
    torch.manual_seed(9)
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
    )
    cfg._attn_implementation = "sdpa"
    legacy = PretrainedSPS(Qwen3ForCausalLM(cfg)).eval()
    attach_slot_projections(legacy, "q_sps", width=2)
    wide = PretrainedSPS(Qwen3ForCausalLM(cfg)).eval()
    attach_slot_projections(wide, "q_sps", width=5)
    pairs = zip(legacy.named_parameters(), wide.named_parameters(), strict=True)
    for (legacy_name, legacy_parameter), (wide_name, wide_parameter) in pairs:
        assert legacy_name == wide_name
        wide_parameter.data.copy_(legacy_parameter.data)
    mtp = QwenSPSMTP(wide, 4).eval()
    ids = torch.tensor([[2, 4, 8, 6, 3]])
    with torch.no_grad():
        torch.testing.assert_close(
            mtp(ids).logits[:, :, 0], legacy(ids).logits, atol=1e-6, rtol=1e-5
        )


@pytest.mark.parametrize("mode", ["q_sps", "qkv_sps"])
def test_staged_training_freezes_backbone_and_trains_sps_side(mode):
    from experiments.qwen_slot_mtp import SlotMTPRun
    from workloads.adaptation.qwen_slot_mtp import optimizer_for

    sps, model = tiny(mode=mode)
    run = SlotMTPRun(mode, "train", 4, 3277, "probe")
    tokens = torch.tensor([[1, 2, 3, 4, 5]])
    labels = horizon_targets(tokens, torch.ones_like(tokens), 4)
    slot = {
        name: parameter.detach().clone()
        for name, parameter in sps.named_parameters()
        if ".slot." in name
    }
    parent = sps.prediction.detach().clone()
    real = {
        name: parameter.detach().clone()
        for name, parameter in sps.named_parameters()
        if name.startswith("backbone.") and ".slot." not in name
    }
    optimizer = optimizer_for(model, run, frozen=True)
    assert optimizer.param_groups[0]["lr"] == run.embed_lr
    loss, count = model(tokens[:, :-1], targets=labels)
    loss.backward()
    # Stage one supervises horizons 1..3 only (embedding_only) and trains only
    # the horizon embeddings.
    assert count == 6
    assert model.new_embeddings.grad.abs().sum() > 0
    assert model.prediction.grad is None
    assert all(p.grad is None for p in model.backbone.parameters())
    optimizer.step()
    assert torch.equal(parent, model.prediction)
    model.zero_grad()
    optimizer = optimizer_for(model, run, frozen=False)
    assert optimizer.param_groups[0]["lr"] == run.sps_lr
    # Stage two must re-enable exactly the SPS side, including every slot
    # projection (k and v as well in qkv_sps mode).
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trainable == {"prediction", "new_embeddings"} | set(slot)
    loss, count = model(tokens[:, :-1], targets=labels)
    loss.backward()
    optimizer.step()
    # Stage two also supervises horizon 0 and trains prediction plus slot
    # projections, leaving the real path bitwise unchanged.
    assert count == 10
    assert not torch.equal(parent, model.prediction)
    moved = {
        name: parameter
        for name, parameter in sps.named_parameters()
        if ".slot." in name
    }
    assert any(not torch.equal(v, slot[name]) for name, v in moved.items())
    for name, parameter in real.items():
        assert torch.equal(
            dict(sps.named_parameters())[name].detach(), parameter
        ), name


def test_real_path_drift_flags_perturbed_checkpoint():
    from workloads.adaptation.qwen_slot_mtp import pristine_real_path, real_path_drift

    sps, _ = tiny()
    pristine = pristine_real_path(sps)
    assert real_path_drift(sps, pristine) == []
    target = "backbone.model.layers.0.self_attn.q_proj.real.weight"
    with torch.no_grad():
        dict(sps.named_parameters())[target].add_(1.0)
    assert real_path_drift(sps, pristine) == [target]


def test_route_prediction_routes_width_five_and_legacy_width_two():
    from types import SimpleNamespace

    from workloads.serving.slot_route import route_prediction

    hidden, out = 5, 3
    projection = torch.nn.Linear(hidden, out, bias=False)
    with torch.no_grad():
        projection.weight.copy_(
            torch.arange(out * hidden, dtype=torch.float32).reshape(out, hidden)
        )
    for horizons in (4, 1):
        width = horizons + 1
        model = SimpleNamespace(sps_horizons=horizons)
        x = torch.randn(10, hidden)
        packed = torch.full((10, out), -7.0)
        routed, bias = route_prediction(
            projection, model, None, (x,), (packed, None)
        )
        positions = torch.arange(10)
        real_rows = positions[positions % width == 0]
        slot_rows = positions[positions % width != 0]
        assert torch.equal(
            routed[real_rows], torch.full((len(real_rows), out), -7.0)
        )
        assert torch.equal(routed[slot_rows], projection(x[slot_rows]))
        assert bias is None


def test_pristine_capture_precedes_checkpoint_load():
    # Mirrors the resume sequence in train(): the baseline is captured from
    # the freshly loaded parent, then latest.pt is loaded on top. A poisoned
    # real-path weight in the checkpoint must be flagged against the parent.
    from workloads.adaptation.qwen_slot_mtp import pristine_real_path, real_path_drift

    sps, _ = tiny()
    pristine = pristine_real_path(sps)
    state = {name: value.detach().clone() for name, value in sps.state_dict().items()}
    target = "backbone.model.layers.0.self_attn.q_proj.real.weight"
    state[target].add_(1.0)
    sps.load_state_dict(state)
    assert real_path_drift(sps, pristine) == [target]
    with torch.no_grad():
        dict(sps.named_parameters())[target].copy_(pristine[target])
    assert real_path_drift(sps, pristine) == []


def test_labels_for_shapes_and_masks():
    row = np.arange(513, dtype=np.uint32) % 29 + 1
    inputs, labels = labels_for(row, torch.device("cpu"), 4)
    assert inputs.shape == (1, 512)
    assert labels.shape == (1, 512, 4)
    assert (labels[0, :, 0] == row.astype(np.int64)[None, 1:513]).all()
    assert (labels[0, -1:, 1] == -100).all()
    assert (labels[0, -2:, 2] == -100).all()
    assert (labels[0, -3:, 3] == -100).all()


@pytest.mark.cuda
@pytest.mark.slow
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("mode", ["q_sps", "qkv_sps"])
def test_trained_parent_parity_at_mtp_width(mode):
    from experiments.qwen_slot_mtp import SlotMTPRun
    from workloads.adaptation.qwen_slot_mtp import load_slot_model, parent_parity

    run = SlotMTPRun(mode, "train", 4, 3277, "probe")
    device = torch.device("cuda")
    model = load_slot_model(run, device).eval()
    reference = torch.load(
        run.parent_export.parent / "reference.pt", weights_only=True, map_location="cpu"
    )
    with torch.no_grad():
        parity = parent_parity(QwenSPSMTP(model, run.horizons).to(device), reference, device)
    assert parity["first"] == reference["first"]
