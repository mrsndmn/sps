"""Anchored slot drafting: layout, masks, targets, KL objective and schedule contracts."""

import math

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from modeling.models.sps.pretrained import PretrainedSPS
from workloads.adaptation.qwen_slot_orthrus import check_trainable
from workloads.adaptation.slot_anchors import (
    TWINNED,
    AnchoredSlots,
    TwinnedSlots,
    attach_anchored_projections,
    block_kl,
    block_targets,
    cosine_schedule,
    dense_logits,
    dense_mask,
    horizon_metrics,
    row_rule,
    sample_anchors,
    teacher_states,
)
from workloads.serving.vllm_sps_model import visibility


def backbone(seed=7, head_dim=8):
    torch.manual_seed(seed)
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
        tie_word_embeddings=True,
    )
    cfg._attn_implementation = "sdpa"
    return PretrainedSPS(Qwen3ForCausalLM(cfg)).eval()


def tiny(horizons=4, embeddings="distinct", mask="causal", backend="sdpa", seed=7):
    sps = backbone(seed)
    attach_anchored_projections(sps)
    model = AnchoredSlots(sps, horizons, embeddings, mask, backend=backend).eval()
    with torch.no_grad():
        model.embeddings.normal_()
        for name, parameter in model.named_parameters():
            if ".slot." in name:
                parameter.normal_(std=0.2)
    return sps, model


def test_real_rows_reproduce_the_backbone_and_ignore_slots():
    sps = backbone()
    ids = torch.randint(1, 31, (2, 20))
    with torch.no_grad():
        reference = sps.backbone(ids, use_cache=False).logits
    attach_anchored_projections(sps)
    model = AnchoredSlots(sps, 4, "distinct", "causal").eval()
    anchors = torch.arange(16)[None].expand(2, -1)
    with torch.no_grad():
        real, _ = model(ids, anchors)
        torch.testing.assert_close(model.backbone.lm_head(real), reference, atol=1e-5, rtol=1e-5)
        for name, parameter in model.named_parameters():
            if ".slot." in name or name == "embeddings":
                parameter.add_(1.0)
        again, _ = model(ids, anchors)
    torch.testing.assert_close(model.backbone.lm_head(again), reference, atol=1e-5, rtol=1e-5)


def test_causal_anchored_slots_match_the_interleaved_dense_layout():
    _, model = tiny(horizons=4, embeddings="distinct", mask="causal")
    ids = torch.randint(1, 31, (1, 24))
    anchors = torch.arange(20)[None]
    with torch.no_grad():
        real, slots = model(ids, anchors)
        dense = dense_logits(model, ids, anchors)
    assert real.shape == (1, 24, 24) and slots.shape == (1, 20, 4, 24)
    torch.testing.assert_close(model.backbone.lm_head(slots), dense, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("embeddings", ["distinct", "shared"])
@pytest.mark.parametrize("mask", ["causal", "bidirectional"])
def test_mask_decides_whether_later_horizons_are_visible(embeddings, mask):
    horizons = 4
    _, model = tiny(horizons=horizons, embeddings=embeddings, mask=mask)
    assert model.embeddings.shape[0] == (1 if embeddings == "shared" else horizons)
    ids = torch.randint(1, 31, (1, 16))
    anchors = torch.arange(12)[None]
    last = 16 + torch.arange(12) * horizons + horizons - 1

    def blank_last_horizon(module, args, kwargs):
        hidden = args[0].clone()
        hidden[:, last] = 0.0
        return (hidden, *args[1:]), kwargs

    with torch.no_grad():
        before = model.backbone.lm_head(model(ids, anchors)[1])
        handle = model.backbone.model.layers[-1].register_forward_pre_hook(
            blank_last_horizon, with_kwargs=True
        )
        after = model.backbone.lm_head(model(ids, anchors)[1])
        handle.remove()
    moved = (after - before).abs().amax(dim=(0, 1, 3))
    assert moved[horizons - 1] > 1e-3
    if mask == "bidirectional":
        assert all(value > 1e-3 for value in moved[: horizons - 1])
    else:
        assert all(value < 1e-5 for value in moved[: horizons - 1])


def test_causal_row_rule_equals_the_dense_visibility():
    horizons, length = 4, 12
    width = horizons + 1
    anchors = torch.arange(length - horizons)[None]
    index = torch.arange(length + anchors.shape[1] * horizons)
    anchored = row_rule(anchors, length, horizons, False)(
        torch.tensor(0), 0, index[:, None], index[None, :]
    )
    dense = torch.arange(length * width)
    expected = visibility(dense[:, None], dense[None, :], horizons)
    for position in range(length - horizons):
        for horizon in range(1, horizons + 1):
            query = length + position * horizons + horizon - 1
            dense_query = position * width + horizon
            for other in range(length):
                assert bool(anchored[query, other]) == bool(expected[dense_query, other * width])
            for block in range(length - horizons):
                for level in range(1, horizons + 1):
                    key = length + block * horizons + level - 1
                    assert bool(anchored[query, key]) == bool(
                        expected[dense_query, block * width + level]
                    )


def test_real_rows_never_read_slot_rows():
    horizons, length, count = 3, 10, 6
    index = torch.arange(length + count * horizons)
    for bidirectional in (False, True):
        rule = row_rule(torch.arange(count)[None], length, horizons, bidirectional)
        mask = rule(torch.tensor(0), 0, index[:, None], index[None, :])
        assert not mask[:length, length:].any()
        lower = torch.ones(length, length, dtype=torch.bool).tril()
        assert torch.equal(mask[:length, :length], lower)
        blocks = mask[length:, length:].reshape(count, horizons, count, horizons)
        own = blocks[torch.arange(count), :, torch.arange(count), :]
        off = blocks.clone()
        off[torch.arange(count), :, torch.arange(count), :] = False
        assert not off.any() and own.diagonal(dim1=1, dim2=2).all()
        assert torch.equal(own, own.tril()) == (not bidirectional)
        assert (own.triu(1).any(dim=(1, 2)) == bidirectional).all()


def test_block_targets_require_an_assistant_gap_inside_the_row():
    tokens = torch.arange(10)[None]
    assistant = torch.tensor([[0, 0, 1, 1, 1, 1, 0, 1, 1, 1]])
    teacher, valid = block_targets(tokens, assistant, torch.tensor([[1, 5, 7]]), 6)
    assert valid[0, 0].tolist() == [True] * 4 + [False] * 2
    assert teacher[0, 0].tolist() == [1, 2, 3, 4, 5, 6]
    assert not valid[0, 1].any()
    assert valid[0, 2].tolist() == [True, True, False, False, False, False]


def test_sample_anchors_prefer_assistant_successors():
    assistant = torch.tensor([[0, 0, 1, 1, 1, 0, 1, 1]])
    first = sample_anchors(assistant, 3, torch.Generator().manual_seed(1))
    again = sample_anchors(assistant, 3, torch.Generator().manual_seed(1))
    other = sample_anchors(assistant, 3, torch.Generator().manual_seed(2))
    assert torch.equal(first, again) and not torch.equal(first, other)
    assert first.shape == (1, 3) and len(set(first[0].tolist())) == 3
    assert assistant[0, first[0] + 1].all()
    crowded = sample_anchors(assistant, 6, torch.Generator().manual_seed(3))
    assert len(set(crowded[0].tolist())) == 6
    assert assistant[0, crowded[0] + 1].sum() == 5


def test_block_kl_matches_the_dense_reference_and_ignores_invalid_pairs():
    torch.manual_seed(3)
    student = torch.randn(5, 7, requires_grad=True)
    teacher = torch.randn(5, 7, requires_grad=True)
    weight = torch.randn(4, 7)
    valid = torch.tensor([True, True, False, True, True])
    total, count = block_kl(student, teacher, weight, valid, chunk=2)
    target = torch.softmax(teacher[valid] @ weight.T, -1)
    source = torch.log_softmax(student[valid] @ weight.T, -1)
    expected = (target * (torch.log(target) - source)).sum()
    assert count == 4
    torch.testing.assert_close(total, expected)
    torch.testing.assert_close(total, block_kl(student, teacher, weight, valid, chunk=64)[0])
    total.backward()
    assert student.grad[valid].abs().sum() > 0 and student.grad[~valid].abs().sum() == 0
    assert teacher.grad is None


def test_block_kl_without_valid_pairs_stays_in_the_graph():
    # About 5% of packed rows hold no assistant output; their rank must still
    # take part in every backward of a step.
    student = torch.randn(2, 3, 7, requires_grad=True)
    empty = torch.zeros(2, 3, dtype=torch.bool)
    loss, count = block_kl(student, torch.randn(2, 3, 7), torch.randn(4, 7), empty, chunk=4)
    assert count == 0 and loss.item() == 0.0 and loss.requires_grad
    assert loss.dtype == torch.float32
    loss.backward()
    assert student.grad is not None and student.grad.abs().sum() == 0


@pytest.mark.parametrize("embeddings", ["distinct", "shared"])
@pytest.mark.parametrize("mask", ["causal", "bidirectional"])
def test_empty_pair_backward_reaches_every_trainable_parameter(embeddings, mask):
    # DDP completes its all-reduce only if every trainable tensor gets a gradient.
    _, model = tiny(horizons=3, embeddings=embeddings, mask=mask)
    ids = torch.randint(1, 31, (1, 10))
    anchors = torch.arange(6)[None]
    real, slots = model(ids, anchors)
    loss, count = block_kl(
        slots,
        torch.zeros_like(slots),
        model.backbone.lm_head.weight,
        torch.zeros(1, 6, 3, dtype=torch.bool),
        chunk=8,
    )
    loss.backward()
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert count == 0 and trainable
    assert all(p.grad is not None and p.grad.abs().sum() == 0 for p in trainable)


def test_horizon_metrics_count_pairs_and_agreement():
    torch.manual_seed(5)
    teacher = torch.randn(1, 2, 3, 7)
    weight = torch.randn(4, 7)
    valid = torch.tensor([[[True, False, True], [True, True, False]]])
    sums = horizon_metrics(teacher, teacher, weight, valid, chunk=2)
    assert sums[:, 2].tolist() == [2.0, 1.0, 1.0]
    assert sums[:, 1].tolist() == [2.0, 1.0, 1.0]
    assert sums[:, 0].abs().max() == 0.0


def test_cosine_schedule_warms_up_then_decays_to_zero():
    parameter = torch.nn.Parameter(torch.zeros(()))
    optimizer = torch.optim.SGD([parameter], lr=1.0)
    schedule = cosine_schedule(optimizer, warmup=2, total=10)
    factors = [optimizer.param_groups[0]["lr"]]
    for _ in range(10):
        optimizer.step()
        schedule.step()
        factors.append(optimizer.param_groups[0]["lr"])
    assert factors[:3] == [0.5, 1.0, 1.0]
    assert factors[9] == pytest.approx(0.5 * (1 + math.cos(math.pi * 7 / 8)))
    assert factors[10] == 0.0


def test_only_slots_and_embeddings_train_and_the_real_path_stays_fixed():
    _, model = tiny(horizons=3)
    ids = torch.randint(1, 31, (1, 14))
    anchors = sample_anchors(torch.ones_like(ids), 4, torch.Generator().manual_seed(11))
    teacher, valid = block_targets(ids, torch.ones_like(ids), anchors, 3)
    names = dict(model.named_parameters())
    trainable = {n for n, p in names.items() if p.requires_grad}
    assert trainable == {"embeddings"} | {n for n in names if ".slot." in n}
    frozen = {n: p.detach().clone() for n, p in names.items() if n not in trainable}
    slots_before = {n: p.detach().clone() for n, p in names.items() if ".slot." in n}
    real, slots = model(ids, anchors)
    loss, _ = block_kl(
        slots, teacher_states(real, teacher), model.backbone.lm_head.weight, valid, 8
    )
    loss.backward()
    assert model.embeddings.grad.abs().sum() > 0
    assert all(p.grad is not None for n, p in names.items() if ".slot." in n)
    assert all(p.grad is None for n, p in names.items() if n in frozen)
    torch.optim.AdamW([p for p in names.values() if p.requires_grad], lr=1e-3).step()
    for name, value in frozen.items():
        assert torch.equal(names[name].detach(), value), name
    assert any(
        not torch.equal(names[name].detach(), value)
        for name, value in slots_before.items()
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_flex_attention_reproduces_the_dense_mask_on_cuda():
    # FlexAttention needs a head dimension of at least 16.
    sps = backbone(head_dim=16)
    attach_anchored_projections(sps)
    model = AnchoredSlots(sps, 4, "distinct", "causal", backend="flex_attention").cuda()
    with torch.no_grad():
        model.embeddings.normal_()
        ids = torch.randint(1, 31, (2, 24)).cuda()
        anchors = torch.stack([torch.arange(20), torch.arange(20).flip(0)]).cuda()
        real, slots = model(ids, anchors)
        model.set_backend("sdpa")
        dense_real, dense_slots = model(ids, anchors)
        model.set_backend("flex_attention")
        model.bidirectional = True
        _, wide = model(ids, anchors)
        model.set_backend("sdpa")
        _, dense_wide = model(ids, anchors)
    torch.testing.assert_close(slots, dense_slots, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(real, dense_real, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(wide, dense_wide, atol=1e-4, rtol=1e-4)
    assert not torch.equal(wide, slots)


def test_round_tokens_count_both_serving_loops():
    from workloads.adaptation.slot_anchors import round_tokens

    agreements = [0.5, 0.5, 0.5, 0.25]
    # Anchored on the pending token the drafts read horizons 1..3; the fused
    # loop reads 2..4 of the group before it.
    assert round_tokens(agreements, 3, 1) == pytest.approx(1 + 0.5 + 0.25 + 0.125)
    assert round_tokens(agreements, 3, 2) == pytest.approx(1 + 0.5 + 0.25 + 0.0625)
    assert round_tokens(agreements, 4, 1) == pytest.approx(1 + 0.5 + 0.25 + 0.125 + 0.03125)
    assert round_tokens([0.0, 1.0], 2, 1) == 1.0


def twin_weights(model):
    return {
        f"backbone.model.layers.{layer}.self_attn.{name}.slot.weight"
        for layer in range(len(model.backbone.model.layers))
        for name in TWINNED
    }


def shake(model):
    """Random embeddings and twins, so that no twin equals its frozen weight."""
    with torch.no_grad():
        model.embeddings.normal_()
        for name, parameter in model.named_parameters():
            if ".slot." in name:
                parameter.normal_(std=0.2)
    return model


@pytest.mark.parametrize("embeddings", ["distinct", "shared"])
@pytest.mark.parametrize("mask", ["causal", "bidirectional"])
def test_twinned_slots_start_as_the_qkv_model(embeddings, mask):
    # Every twin is a copy of its frozen weight, so nothing changes until training.
    first, second = backbone(), backbone()
    attach_anchored_projections(first)
    attach_anchored_projections(second, TWINNED)
    plain = AnchoredSlots(first, 4, embeddings, mask).eval()
    twin = TwinnedSlots(second, 4, embeddings, mask).eval()
    ids = torch.randint(1, 31, (2, 16))
    anchors = torch.stack([torch.arange(12), torch.arange(12).flip(0)])
    with torch.no_grad():
        real, slots = plain(ids, anchors)
        twin_real, twin_slots = twin(ids, anchors)
    torch.testing.assert_close(twin_real, real, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(twin_slots, slots, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("mask", ["causal", "bidirectional"])
def test_twinned_slots_train_the_orthrus_set_and_keep_the_real_path(mask):
    sps = backbone()
    ids = torch.randint(1, 31, (1, 14))
    with torch.no_grad():
        reference = sps.backbone(ids, use_cache=False).logits
    attach_anchored_projections(sps, TWINNED)
    model = TwinnedSlots(sps, 3, "distinct", mask).eval()
    check_trainable(model)
    names = dict(model.named_parameters())
    trainable = {n for n, p in names.items() if p.requires_grad}
    assert trainable == {"embeddings"} | twin_weights(model)
    frozen = {n: p.detach().clone() for n, p in names.items() if n not in trainable}
    anchors = torch.tensor([[2, 5, 9]])
    real, slots = model(ids, anchors)
    teacher, valid = block_targets(ids, torch.ones_like(ids), anchors, 3)
    loss, _ = block_kl(
        slots, teacher_states(real, teacher), model.backbone.lm_head.weight, valid, 8
    )
    loss.backward()
    assert all(
        names[n].grad is not None and names[n].grad.abs().sum() > 0 for n in trainable
    )
    assert all(p.grad is None for n, p in names.items() if n in frozen)
    torch.optim.AdamW([p for p in names.values() if p.requires_grad], lr=1e-3).step()
    for name, value in frozen.items():
        assert torch.equal(names[name].detach(), value), name
    with torch.no_grad():
        real, _ = model(ids, anchors)
    torch.testing.assert_close(model.backbone.lm_head(real), reference, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("mask", ["causal", "bidirectional"])
def test_each_twin_moves_the_slot_rows_and_never_the_real_rows(mask):
    ids = torch.randint(1, 31, (1, 14))
    anchors = torch.tensor([[2, 5, 9]])
    with torch.no_grad():
        reference = backbone().backbone(ids, use_cache=False).logits
    for kind in TWINNED:
        sps = backbone()
        attach_anchored_projections(sps, TWINNED)
        model = TwinnedSlots(sps, 3, "distinct", mask).eval()
        with torch.no_grad():
            before = model.backbone.lm_head(model(ids, anchors)[1])
            for layer in model.backbone.model.layers:
                getattr(layer.self_attn, kind).slot.weight.add_(1.0)
            real, slots = model(ids, anchors)
            real, slots = model.backbone.lm_head(real), model.backbone.lm_head(slots)
        torch.testing.assert_close(real, reference, atol=1e-5, rtol=1e-5)
        moved = (slots - before).abs().amax(dim=(0, 1, 3))
        assert moved.min() > 1e-4, kind


def row_reference(model, ids, anchors):
    """The twinned forward with one dense mask and the weights chosen row by row."""
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb, repeat_kv

    backbone = model.backbone
    batch, length = ids.shape
    horizons, count = model.horizons, anchors.shape[1]
    real = backbone.get_input_embeddings()(ids)
    table = model.embeddings.expand(horizons, -1) if model.shared else model.embeddings
    slots = table[None, None].expand(batch, count, horizons, -1)
    states = torch.cat((real, slots.reshape(batch, -1, real.shape[-1])), 1)
    positions = torch.cat(
        (
            torch.arange(length)[None].expand(batch, -1),
            (anchors[:, :, None] + torch.arange(1, horizons + 1)).reshape(batch, -1),
        ),
        1,
    )
    allowed = dense_mask(anchors, length, horizons, model.bidirectional)
    additive = torch.zeros(allowed.shape).masked_fill(~allowed, torch.finfo(states.dtype).min)
    heads = model.config.num_attention_heads
    groups = model.config.num_key_value_heads

    def route(module, x):
        return torch.cat((module.real(x[:, :length]), module.slot(x[:, length:])), 1)

    hidden = states
    cos, sin = backbone.model.rotary_emb(hidden, positions)
    for layer in backbone.model.layers:
        attention = layer.self_attn
        dim = attention.head_dim
        normed = layer.input_layernorm(hidden)
        shape, kv_shape = (batch, -1, heads, dim), (batch, -1, groups, dim)
        query = route(attention.q_norm, route(attention.q_proj, normed).view(shape))
        key = route(attention.k_norm, route(attention.k_proj, normed).view(kv_shape))
        value = route(attention.v_proj, normed).view(kv_shape)
        query, key, value = (x.transpose(1, 2) for x in (query, key, value))
        query, key = apply_rotary_pos_emb(query, key, cos, sin)
        key, value = (repeat_kv(x, heads // groups) for x in (key, value))
        scores = query @ key.transpose(-1, -2) * attention.scaling + additive
        attended = (scores.softmax(-1) @ value).transpose(1, 2).reshape(batch, -1, heads * dim)
        hidden = hidden + route(attention.o_proj, attended)
        hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
    hidden = backbone.model.norm(hidden)
    return hidden[:, :length], hidden[:, length:].reshape(
        batch, count, horizons, hidden.shape[-1]
    )


@pytest.mark.parametrize("embeddings", ["distinct", "shared"])
@pytest.mark.parametrize("mask", ["causal", "bidirectional"])
def test_twinned_slots_match_a_row_by_row_reference(embeddings, mask):
    sps = backbone()
    attach_anchored_projections(sps, TWINNED)
    model = shake(TwinnedSlots(sps, 4, embeddings, mask).eval())
    ids = torch.randint(1, 31, (2, 16))
    anchors = torch.stack(
        [torch.arange(12), torch.tensor([1, 3, 4, 7, 8, 9, 10, 11, 12, 13, 14, 15])]
    )
    with torch.no_grad():
        real, slots = model(ids, anchors)
        expected_real, expected_slots = row_reference(model, ids, anchors)
    torch.testing.assert_close(real, expected_real, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(slots, expected_slots, atol=1e-4, rtol=1e-4)


def test_check_trainable_refuses_any_other_trainable_set():
    _, plain = tiny(horizons=3)
    check_trainable(plain)
    sps = backbone()
    attach_anchored_projections(sps, TWINNED)
    model = TwinnedSlots(sps, 3, "shared", "bidirectional").eval()
    check_trainable(model)
    names = dict(model.named_parameters())
    names["backbone.model.layers.0.self_attn.q_proj.real.weight"].requires_grad_(True)
    with pytest.raises(RuntimeError, match="Unexpected trainable"):
        check_trainable(model)
    names["backbone.model.layers.0.self_attn.q_proj.real.weight"].requires_grad_(False)
    names["backbone.model.layers.1.self_attn.o_proj.slot.weight"].requires_grad_(False)
    with pytest.raises(RuntimeError, match="Unexpected trainable"):
        check_trainable(model)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("mask", ["causal", "bidirectional"])
def test_twinned_flex_attention_matches_sdpa_on_cuda(mask):
    # FlexAttention needs a head dimension of at least 16.
    sps = backbone(head_dim=16)
    attach_anchored_projections(sps, TWINNED)
    model = shake(
        TwinnedSlots(sps, 4, "distinct", mask, backend="flex_attention").cuda().eval()
    )
    with torch.no_grad():
        ids = torch.randint(1, 31, (2, 24)).cuda()
        anchors = torch.stack([torch.arange(20), torch.arange(20).flip(0)]).cuda()
        wide_real, wide = model(ids, anchors)
        model.set_backend("sdpa")
        real, slots = model(ids, anchors)
    torch.testing.assert_close(wide_real, real, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(wide, slots, atol=1e-4, rtol=1e-4)
