"""Anchored slot drafting: every horizon is read at a fixed set of anchor positions."""

from contextlib import contextmanager
from copy import deepcopy
import math
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from modeling.models.sps.slot import SlotProjection

# Importing the module registers the autocast-safe FlexAttention kernel.
from workloads.serving import vllm_sps_model
from workloads.serving.vllm_sps_model import QwenSPSMTP

EMBEDDINGS = ("distinct", "shared")
MASKS = ("causal", "bidirectional")
PROJECTIONS = ("q_proj", "k_proj", "v_proj")
# The trainable set of Orthrus: the projections above, the output projection and
# the two attention norms.
TWINNED = PROJECTIONS + ("o_proj", "q_norm", "k_norm")


class AnchoredProjection(nn.Module):
    """Frozen module for the leading real rows, trainable copy for the slot rows."""

    def __init__(self, original):
        super().__init__()
        self.real = original
        self.slot = deepcopy(original).requires_grad_(True)
        self.real_count = 0

    def forward(self, x):
        count = self.real_count
        real = self.real(x[:, :count])
        output = torch.empty(
            (*x.shape[:-1], real.shape[-1]), dtype=real.dtype, device=x.device
        )
        output[:, :count] = real
        output[:, count:] = self.slot(x[:, count:])
        return output


def attach_anchored_projections(sps, kinds=PROJECTIONS):
    if sps.config.model_type != "qwen3" or not sps.sps:
        raise ValueError("Expected a Qwen3 SPS model")
    sps.set_stage(True)
    for layer in sps.backbone.model.layers:
        for name in kinds:
            setattr(
                layer.self_attn, name, AnchoredProjection(getattr(layer.self_attn, name))
            )


def set_real_count(model, count):
    """Send the first `count` rows of every layer through the frozen weights."""
    for layer in model.backbone.model.layers:
        for module in layer.self_attn.children():
            if isinstance(module, AnchoredProjection):
                module.real_count = count


def row_rule(anchors, length, horizons, bidirectional):
    """Attention over rows [real tokens | anchor blocks], each block ordered by horizon."""
    count = anchors.shape[1]

    def allowed(b, h, q, k):
        real_q, real_k = q < length, k < length
        block_q = ((q - length) // horizons).clamp(0, count - 1)
        block_k = (k - length) // horizons
        context = real_k & (k <= anchors[b, block_q])
        block = (block_q == block_k) & ~real_k
        return torch.where(
            real_q,
            real_k & (k <= q),
            context | (block if bidirectional else block & (k <= q)),
        )

    return allowed


def dense_mask(anchors, length, horizons, bidirectional):
    rule = row_rule(anchors, length, horizons, bidirectional)
    rows = length + anchors.shape[1] * horizons
    index = torch.arange(rows, device=anchors.device)
    query, key = index[:, None], index[None, :]
    masks = [
        rule(torch.tensor(batch, device=anchors.device), 0, query, key)
        for batch in range(anchors.shape[0])
    ]
    return torch.stack(masks)[:, None]


class AnchoredSlots(nn.Module):
    # The attention modules whose slot copy trains.
    kinds = PROJECTIONS

    def __init__(self, sps, horizons, embeddings, mask, *, backend="sdpa"):
        super().__init__()
        if not sps.sps or sps.config.model_type != "qwen3" or horizons < 1:
            raise ValueError("Expected a Qwen3 SPS model and a positive horizon count")
        if embeddings not in EMBEDDINGS or mask not in MASKS:
            raise ValueError("Unknown embedding or mask mode")
        if backend not in {"sdpa", "flex_attention"}:
            raise ValueError("Unsupported attention backend")
        self.backbone = sps.backbone
        self.config = sps.config
        self.embeddings = nn.Parameter(
            sps.prediction.detach().repeat(horizons if embeddings == "distinct" else 1, 1)
        )
        self.horizons = horizons
        self.shared = embeddings == "shared"
        self.bidirectional = mask == "bidirectional"
        self.backend = backend
        self.set_backend(backend)

    def set_backend(self, backend):
        self.backend = backend
        self.backbone.set_attn_implementation(
            "sps_flex_attention" if backend == "flex_attention" else backend
        )

    def forward(self, input_ids, anchors):
        batch, length = input_ids.shape
        device = input_ids.device
        horizons = self.horizons
        if int(length + horizons - 1) >= self.config.max_position_embeddings:
            raise ValueError("Slot positions exceed native context")
        real = self.backbone.get_input_embeddings()(input_ids)
        table = self.embeddings.expand(horizons, -1) if self.shared else self.embeddings
        slots = table[None, None].expand(batch, anchors.shape[1], horizons, -1)
        states = torch.cat((real, slots.reshape(batch, -1, real.shape[-1]).to(real.dtype)), 1)
        positions = torch.cat(
            (
                torch.arange(length, device=device)[None].expand(batch, -1),
                (anchors[:, :, None] + torch.arange(1, horizons + 1, device=device)).reshape(
                    batch, -1
                ),
            ),
            1,
        )
        total = length + anchors.shape[1] * horizons
        for layer in self.backbone.model.layers:
            for name in PROJECTIONS:
                getattr(layer.self_attn, name).real_count = length
        if self.backend == "flex_attention":
            from torch.nn.attention.flex_attention import create_block_mask

            rule = row_rule(anchors, length, horizons, self.bidirectional)
            attention = create_block_mask(
                rule, batch, None, total, total, device=str(device), _compile=True
            )
        else:
            attention = dense_mask(anchors, length, horizons, self.bidirectional)
        hidden = self.backbone.model(
            inputs_embeds=states,
            position_ids=positions,
            attention_mask={"full_attention": attention},
            use_cache=False,
        ).last_hidden_state
        slots = hidden[:, length:].reshape(batch, anchors.shape[1], horizons, hidden.shape[-1])
        return hidden[:, :length], slots


class TwinnedSlots(AnchoredSlots):
    """Anchored slots that also train an output projection and two norms per layer."""

    kinds = TWINNED

    def forward(self, input_ids, anchors):
        length = input_ids.shape[1]
        for layer in self.backbone.model.layers:
            for name in TWINNED[len(PROJECTIONS) :]:
                getattr(layer.self_attn, name).real_count = length
        return super().forward(input_ids, anchors)


@contextmanager
def interleaved(model):
    """Evaluate the dense causal layout of QwenSPSMTP over the anchored model's weights."""
    saved = []
    for layer in model.backbone.model.layers:
        for name in PROJECTIONS:
            anchored = getattr(layer.self_attn, name)
            dense = SlotProjection(anchored.real, width=model.horizons + 1)
            dense.slot = anchored.slot
            saved.append((layer.self_attn, name, anchored))
            setattr(layer.self_attn, name, dense)
    implementation = model.config._attn_implementation
    try:
        yield
    finally:
        for attention, name, anchored in saved:
            setattr(attention, name, anchored)
        model.backbone.set_attn_implementation(implementation)


def dense_logits(model, input_ids, anchors):
    """Slot logits of the interleaved causal layout; defined for `distinct_causal` only."""
    with interleaved(model), torch.no_grad():
        sps = SimpleNamespace(
            backbone=model.backbone,
            prediction=model.embeddings[0].clone(),
            config=model.config,
            sps=True,
        )
        dense = QwenSPSMTP(sps, model.horizons, backend="sdpa")
        dense.new_embeddings = nn.Parameter(model.embeddings[1:].clone())
        return dense(input_ids, positions=anchors[0]).logits


def block_targets(tokens, assistant, anchors, horizons):
    """Teacher position and validity of each (anchor, horizon): the whole gap is assistant."""
    length = tokens.shape[1]
    gaps = torch.cat((torch.zeros_like(assistant[:, :1]), torch.cumsum(1 - assistant, 1)), 1)
    reach = anchors[:, :, None] + torch.arange(1, horizons + 1, device=tokens.device)
    inside = reach <= length - 1
    end = reach.clamp(max=length - 1)
    crossing = gaps.gather(1, (end + 1).flatten(1)).reshape_as(end)
    opening = gaps[:, 1:].gather(1, anchors)[:, :, None]
    return end - 1, inside & (crossing == opening)


def sample_anchors(assistant, count, generator):
    """Distinct positions whose successor is assistant output; short rows repeat others."""
    keys = torch.rand(
        assistant.shape[0], assistant.shape[1] - 1, generator=generator, device=assistant.device
    )
    keys = torch.where(assistant[:, 1:].bool(), keys, torch.full_like(keys, 2.0))
    return keys.topk(count, dim=1, largest=False).indices


def student_kl(student, target, weight):
    logp = F.log_softmax(F.linear(student, weight).float(), dim=-1)
    return (target.exp() * (target - logp)).sum()


def teacher_logp(teacher, weight):
    with torch.no_grad():
        return F.log_softmax(F.linear(teacher, weight).float(), dim=-1)


def teacher_states(real, teacher):
    """Detached real-row states at every (anchor, horizon) teacher position."""
    batch = torch.arange(real.shape[0], device=real.device)[:, None, None]
    return real.detach()[batch, teacher]


def block_kl(student, teacher, weight, valid, chunk):
    """Summed KL(teacher || student) over valid pairs and their count, chunked by rows."""
    rows, targets = student[valid], teacher[valid]
    if not len(rows):
        # A row without assistant output still has to join the gradient all-reduce.
        return student.float().sum() * 0.0, 0
    total = rows.new_zeros((), dtype=torch.float32)
    for start in range(0, len(rows), chunk):
        piece = rows[start : start + chunk]
        target = teacher_logp(targets[start : start + chunk], weight)
        if torch.is_grad_enabled():
            total = total + checkpoint(student_kl, piece, target, weight, use_reentrant=False)
        else:
            with torch.no_grad():
                total = total + student_kl(piece, target, weight)
    return total, len(rows)


def block_ce(student, labels, weight, valid, decay=None):
    """Hard-label CE of the drafter on the trace tokens, over valid pairs, in one pass.

    With `decay`, horizon h weighs `decay ** (h - 1)`. The returned sum is scaled so that
    dividing it by the returned count gives the weighted mean CE per pair.
    """
    rows, targets = student[valid], labels[valid]
    if not len(rows):
        return student.float().sum() * 0.0, 0
    logp = F.log_softmax(F.linear(rows, weight).float(), dim=-1)
    ce = -logp.gather(1, targets[:, None]).squeeze(1)
    if decay is None:
        return ce.sum(), len(rows)
    horizons = torch.arange(student.shape[2], device=student.device, dtype=torch.float32)
    pair_weights = (decay**horizons).expand(student.shape[:3])[valid]
    return (ce * pair_weights).sum() * (len(rows) / pair_weights.sum()), len(rows)


@torch.no_grad()
def horizon_metrics(student, teacher, weight, valid, chunk):
    """Per-horizon [summed KL, greedy agreements, pairs] against the frozen teacher."""
    rows, targets = student[valid], teacher[valid]
    horizons = torch.arange(student.shape[2], device=student.device).expand_as(valid)[valid]
    sums = torch.zeros(student.shape[2], 3, dtype=torch.float64, device=student.device)
    for start in range(0, len(rows), chunk):
        piece = slice(start, start + chunk)
        target = teacher_logp(targets[piece], weight)
        logp = F.log_softmax(F.linear(rows[piece], weight).float(), dim=-1)
        kl = (target.exp() * (target - logp)).sum(-1)
        agree = (logp.argmax(-1) == target.argmax(-1)).to(kl.dtype)
        sums.index_add_(
            0, horizons[piece], torch.stack((kl, agree, torch.ones_like(kl)), 1).double()
        )
    return sums


def round_tokens(agreements, drafts, first):
    """Tokens a verify round commits when the horizons agree independently: one
    plus the running products of the agreements, the first draft read from
    horizon `first`."""
    total, product = 1.0, 1.0
    for agreement in agreements[first - 1 : first - 1 + drafts]:
        product *= agreement
        total += product
    return total


def cosine_schedule(optimizer, warmup, total):
    def factor(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
