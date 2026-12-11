"""Anchored drafting on the from-scratch causal and SPS transformers."""

from contextlib import contextmanager
from importlib import import_module

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

from modeling.models.model import apply_rotary_emb
from modeling.models.sps.core import SPSModelBase
from workloads.adaptation.slot_anchors import teacher_logp

COMPILE_PREFIX = "_orig_mod."


def build(spec):
    """The model named by a training checkpoint's `_target_` specification."""
    module = import_module(spec["_target_"].rsplit(".", 1)[0])
    config = spec["config"]
    fields = {name: value for name, value in config.items() if name != "_target_"}
    return getattr(module, spec["_target_"].rsplit(".", 1)[1])(
        getattr(module, config["_target_"].rsplit(".", 1)[1])(**fields)
    )


def load_backbone(checkpoint, device):
    """The model stored in a training checkpoint, frozen and without its compile prefix."""
    state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)
    model = build(state["config"]["model"])
    weights = {
        name.removeprefix(COMPILE_PREFIX): value for name, value in state["model"].items()
    }
    model.load_state_dict(weights, strict=True)
    return model.requires_grad_(False).eval().to(device)


def predicts_from_slots(backbone):
    """Whether the model predicts from its slot rows rather than from the real rows."""
    return isinstance(backbone, SPSModelBase)


@contextmanager
def capturing(backbone):
    """Collect the input of every block during one forward pass."""
    inputs = []
    handles = [
        block.register_forward_pre_hook(lambda block, args: inputs.append(args[0]))
        for block in backbone.transformer.h
    ]
    try:
        yield inputs
    finally:
        for handle in handles:
            handle.remove()


@torch.no_grad()
def teacher_pass(backbone, tokens):
    """Block inputs of the real rows and the final states the model predicts from.

    The frozen model runs its own forward, so its predictions are exact. A slot
    model reads none of the text at a position, so its real rows are the keys
    and values the horizon rows attend to, as they are for a causal model.
    """
    slots = predicts_from_slots(backbone)
    with capturing(backbone) as inputs:
        if slots:
            _, _, documents = backbone._expand_real_and_document_idx(tokens)
            final = backbone.forward_hidden_states(
                backbone.add_predict_tokens(tokens), documents_idx_Bx2T=documents
            )
        else:
            final, _, _ = backbone.forward_hidden_states(tokens, torch.zeros_like(tokens))
    if slots:
        return [hidden[:, 0::2] for hidden in inputs], final[:, 1::2]
    return inputs, final


def document_starts(tokens, anchors, eos):
    """First position of the document that holds each anchor."""
    length = tokens.shape[1]
    position = torch.arange(length, device=tokens.device).expand_as(tokens)
    last = torch.where(tokens == eos, position, torch.full_like(position, -1))
    # The anchor itself is never an end-of-document token.
    return torch.gather(last.cummax(1).values + 1, 1, anchors)


def draft_rule(anchors, starts, length, horizons):
    """Attention of the horizon rows: real rows of the anchor's document up to it,
    and the earlier horizons of the same anchor."""

    def allowed(b, h, q, k):
        block = q // horizons
        real = (k < length) & (k <= anchors[b, block]) & (k >= starts[b, block])
        local = (k >= length) & ((k - length) // horizons == block) & (
            (k - length) % horizons <= q % horizons
        )
        return real | local

    return allowed


class Draft(nn.Module):
    """Horizon rows drafted from the real-row keys and values of a frozen model.

    The frozen blocks are used but never trained: each layer gives the draft
    rows a trainable copy of the fused query/key/value projection, while the
    keys and values of the real rows come from the frozen weights.
    """

    # The module lists beside `embeddings` whose weights train.
    trained = ("copies",)

    def __init__(self, backbone, horizons, embedding):
        super().__init__()
        self.backbone = backbone
        self.blocks = backbone.transformer.h
        self.hidden = self.blocks[0].attn.hidden_size
        self.heads = self.blocks[0].attn.n_head
        self.horizons = horizons
        self.embeddings = nn.Parameter(embedding.detach().clone())
        self.copies = nn.ModuleList(
            [nn.Linear(self.hidden, 3 * self.hidden, bias=False) for _ in self.blocks]
        )
        for copy, block in zip(self.copies, self.blocks, strict=True):
            with torch.no_grad():
                copy.weight.copy_(block.attn.c_attn.weight)

    def rows(self, inputs, positions, anchors, starts, real_inputs):
        """Final hidden states of draft rows given their input embeddings.

        Row i of the block mask belongs to anchor i // horizons at horizon
        i % horizons + 1 and sits at the position of the token before the
        one it predicts, as a slot does.
        """
        batch, count = anchors.shape
        rows = count * self.horizons
        length = real_inputs[0].shape[1]
        hidden = inputs.reshape(batch, rows, self.hidden)
        freqs = self.backbone.freqs_cis.to(hidden.device)
        draft_freqs = freqs[positions.reshape(batch, rows)]
        real_freqs = freqs[:length]
        rule = draft_rule(anchors, starts, length, self.horizons)
        mask = create_block_mask(
            rule, batch, None, rows, length + rows, device=str(hidden.device), _compile=True
        )
        for index, (block, copy, real) in enumerate(
            zip(self.blocks, self.copies, real_inputs, strict=True)
        ):
            real = block.attention_norm(real)
            _, key, value = block.attn.c_attn(real).split(self.hidden, dim=2)
            key = self.heads_of(key)
            _, key = apply_rotary_emb(key, key, freqs_cis=real_freqs)
            query, draft_key, draft_value = copy(block.attention_norm(hidden)).split(
                self.hidden, dim=2
            )
            query, draft_key = self.heads_of(query), self.heads_of(draft_key)
            query, draft_key = apply_rotary_emb(query, draft_key, freqs_cis=draft_freqs)
            keys = torch.cat((key, draft_key), dim=1)
            values = torch.cat((self.heads_of(value), self.heads_of(draft_value)), dim=1)
            attended = flex_attention(
                self.channel_last(query),
                self.channel_last(keys),
                self.channel_last(values),
                block_mask=mask,
            )
            attended = attended.transpose(1, 2).reshape(batch, rows, self.hidden)
            hidden = hidden + self.project(index, block, attended)
            hidden = hidden + block.mlp(block.mlp_norm(hidden))
        return self.backbone.transformer.output_norm(hidden).reshape(
            batch, count, self.horizons, self.hidden
        )

    def project(self, index, block, attended):
        """The attention output of the draft rows, here through the frozen weights."""
        return block.attn.c_proj(attended.to(block.attn.c_proj.weight.dtype))

    def forward(self, positions, anchors, starts, real_inputs):
        batch, count = anchors.shape
        rows = count * self.horizons
        index = torch.arange(rows, device=positions.device) % self.horizons
        inputs = self.embeddings[index][None].expand(batch, -1, -1)
        return self.rows(inputs, positions, anchors, starts, real_inputs)

    def heads_of(self, split):
        return split.reshape(*split.shape[:-1], self.heads, -1)

    @staticmethod
    def channel_last(split):
        dtype = torch.get_autocast_dtype(split.device.type)
        return split.transpose(1, 2).to(dtype)


class TwinnedDraft(Draft):
    """A draft that also trains a copy of the output projection of every block.

    These models have no attention norms, so this is the trainable set of
    Orthrus beside the horizon embeddings: the query, key and value projection
    and the output projection.
    """

    trained = ("copies", "outputs")

    def __init__(self, backbone, horizons, embedding):
        super().__init__(backbone, horizons, embedding)
        self.outputs = nn.ModuleList(
            [nn.Linear(self.hidden, self.hidden, bias=False) for _ in self.blocks]
        )
        for output, block in zip(self.outputs, self.blocks, strict=True):
            with torch.no_grad():
                output.weight.copy_(block.attn.c_proj.weight)

    def project(self, index, block, attended):
        return self.outputs[index](attended.to(self.outputs[index].weight.dtype))


@torch.no_grad()
def horizon_metrics(student, teacher, labels, weight, valid, chunk):
    """Per-horizon [summed KL, teacher agreement, text hits, teacher text hits, pairs]."""
    rows, targets, gold = student[valid], teacher[valid], labels[valid]
    horizons = torch.arange(student.shape[2], device=student.device).expand_as(valid)[valid]
    sums = torch.zeros(student.shape[2], 5, dtype=torch.float64, device=student.device)
    for start in range(0, len(rows), chunk):
        piece = slice(start, start + chunk)
        target = teacher_logp(targets[piece], weight)
        logp = F.log_softmax(F.linear(rows[piece], weight).float(), dim=-1)
        kl = (target.exp() * (target - logp)).sum(-1)
        parts = torch.stack(
            (
                kl,
                (logp.argmax(-1) == target.argmax(-1)).to(kl.dtype),
                (logp.argmax(-1) == gold[piece]).to(kl.dtype),
                (target.argmax(-1) == gold[piece]).to(kl.dtype),
                torch.ones_like(kl),
            ),
            1,
        )
        sums.index_add_(0, horizons[piece], parts.double())
    return sums
