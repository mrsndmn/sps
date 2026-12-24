"""vLLM model wrappers for the from-scratch Standard and zero-window SPS XL backbones."""

import torch
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.models.llama import (
    LlamaAttention,
    LlamaDecoderLayer,
    LlamaForCausalLM,
)
from vllm.triton_utils import tl, triton


class GptjRopeAttention(LlamaAttention):
    """Llama attention with the training model's adjacent-pair RoPE layout."""

    def _init_rotary_emb(self, config, quant_config):
        del quant_config
        # The reference model builds complex frequencies over adjacent head pairs.
        self.rotary_emb = get_rope(
            self.head_dim,
            max_position=self.max_position_embeddings,
            is_neox_style=False,
            rope_parameters=getattr(config, "rope_parameters", None),
        )


class GptjRopeLayer(LlamaDecoderLayer):
    def __init__(self, *, vllm_config, prefix="", config=None):
        super().__init__(
            vllm_config=vllm_config,
            prefix=prefix,
            config=config,
            attn_layer_type=GptjRopeAttention,
        )


class StandardXLForCausalLM(LlamaForCausalLM):
    """The pretrained full-attention XL transformer under Llama's vLLM interface."""

    def __init__(self, *, vllm_config, prefix=""):
        super().__init__(vllm_config=vllm_config, prefix=prefix, layer_type=GptjRopeLayer)


@triton.jit
def _prediction_attention_batched(
    Q,
    PK,
    PV,
    CACHE,
    TABLE,
    POS,
    REQ,
    OUT,
    TABLE_STRIDE,
    CS0: tl.constexpr,
    CS1: tl.constexpr,
    CS2: tl.constexpr,
    CS3: tl.constexpr,
    N: tl.constexpr,
    H: tl.constexpr,
    HKV: tl.constexpr,
    D: tl.constexpr,
    PAGE: tl.constexpr,
    SCALE: tl.constexpr,
    BD: tl.constexpr,
    BP: tl.constexpr,
    BK: tl.constexpr,
):
    row = tl.program_id(0)
    head = tl.program_id(1)
    token = row // N
    slot = row % N
    kvhead = head // (H // HKV)
    d = tl.arange(0, BD)
    q = tl.load(Q + (row * H + head) * D + d, d < D, other=0)
    p = tl.arange(0, BP)
    offsets = ((token * N + p[:, None]) * HKV + kvhead) * D + d[None, :]
    within = p <= slot
    k = tl.load(PK + offsets, within[:, None] & (d[None, :] < D), other=0)
    v = tl.load(PV + offsets, within[:, None] & (d[None, :] < D), other=0)
    score = tl.sum(k.to(tl.float32) * q[None, :].to(tl.float32), 1) * SCALE
    score = tl.where(within, score, -float("inf"))
    maximum = tl.max(score, 0)
    prob = tl.exp(score - maximum)
    norm = tl.sum(prob, 0)
    accum = tl.sum(prob[:, None] * v.to(tl.float32), 0)

    pos = tl.load(POS + token)
    req = tl.load(REQ + token).to(tl.int64)
    prefix = pos + 1
    j = tl.arange(0, BK)
    for start in range(0, prefix, BK):
        index = start + j
        valid_index = index < prefix
        page = tl.load(
            TABLE + req * TABLE_STRIDE + (index // PAGE), valid_index, other=0
        ).to(tl.int64)
        cache_offsets = (
            page[:, None] * CS0
            + kvhead * CS1
            + (index[:, None] % PAGE) * CS2
            + d[None, :] * CS3
        )
        valid = valid_index[:, None] & (d[None, :] < D)
        cache_k = tl.load(CACHE + cache_offsets, valid, other=0)
        cache_v = tl.load(CACHE + cache_offsets + D * CS3, valid, other=0)
        cache_score = (
            tl.sum(cache_k.to(tl.float32) * q[None, :].to(tl.float32), 1) * SCALE
        )
        cache_score = tl.where(valid_index, cache_score, -float("inf"))
        new_maximum = tl.maximum(maximum, tl.max(cache_score, 0))
        alpha = tl.exp(maximum - new_maximum)
        cache_prob = tl.exp(cache_score - new_maximum)
        accum = accum * alpha + tl.sum(cache_prob[:, None] * cache_v.to(tl.float32), 0)
        norm = norm * alpha + tl.sum(cache_prob, 0)
        maximum = new_maximum
    tl.store(OUT + (row * H + head) * D + d, accum / norm, d < D)


def prediction_attention(
    q,
    prediction_k,
    prediction_v,
    cache,
    block_table,
    positions,
    request_ids,
):
    """Zero-window SPS prediction queries over per-request paged real KV.

    Each prediction query reads the real positions up to and including its own
    position and its own ephemeral prediction slot.
    """
    tokens, horizons, heads, dim = q.shape
    kvheads = prediction_k.shape[2]
    if (
        cache.ndim != 4
        or cache.shape[1] != kvheads
        or cache.shape[-1] != 2 * dim
        or heads % kvheads
        or positions.numel() != tokens
        or request_ids.numel() != tokens
        or prediction_k.shape != prediction_v.shape
        or prediction_k.shape[:2] != (tokens, horizons)
    ):
        raise ValueError("Unexpected SPS prediction attention shapes")
    q = q.contiguous()
    prediction_k = prediction_k.contiguous()
    prediction_v = prediction_v.contiguous()
    output = torch.empty_like(q)
    _prediction_attention_batched[(tokens * horizons, heads)](
        q,
        prediction_k,
        prediction_v,
        cache,
        block_table,
        positions,
        request_ids,
        output,
        block_table.stride(0),
        *cache.stride(),
        horizons,
        heads,
        kvheads,
        dim,
        cache.shape[2],
        dim**-0.5,
        triton.next_power_of_2(dim),
        triton.next_power_of_2(horizons),
        64,
    )
    return output


class SPSXLForCausalLM(StandardXLForCausalLM):
    """Zero-window SPS XL: each token runs a real and a predict slot at its position."""

    def forward(
        self,
        input_ids,
        positions,
        intermediate_tensors=None,
        inputs_embeds=None,
    ):
        if intermediate_tensors is not None or inputs_embeds is not None:
            raise ValueError("SPS XL supports text input_ids only")
        tokens = input_ids.shape[0]
        width = 2
        real = self.model.embed_input_ids(input_ids)
        predict_id = int(getattr(self.config, "sps_predict_token_id", 50257))
        prediction = self.model.embed_input_ids(
            torch.full_like(input_ids, predict_id)
        ).to(real.dtype)
        x = torch.stack((real, prediction), dim=1).reshape(tokens * width, -1)
        rope_positions = positions.repeat_interleave(width)
        metadata = get_forward_context().attn_metadata
        request_ids = None
        if metadata is not None:
            first = next(iter(metadata.values()))
            query_start = first.query_start_loc[: first.seq_lens.shape[0] + 1]
            lengths = query_start[1:] - query_start[:-1]
            request_ids = torch.repeat_interleave(
                torch.arange(
                    first.seq_lens.shape[0],
                    device=positions.device,
                    dtype=torch.int32,
                ),
                lengths,
            )
            if request_ids.numel() != tokens:
                raise ValueError("SPS XL request mapping does not match tokens")
        residual = None
        for layer in self.model.layers:
            if residual is None:
                residual = x
                normalized = layer.input_layernorm(x)
            else:
                normalized, residual = layer.input_layernorm(x, residual)
            attention = layer.self_attn
            qkv, _ = attention.qkv_proj(normalized)
            q, k, v = qkv.split(
                [attention.q_size, attention.kv_size, attention.kv_size], -1
            )
            q, k = attention.rotary_emb(rope_positions, q, k)
            q = q.reshape(tokens, width, attention.num_heads, attention.head_dim)
            k = k.reshape(tokens, width, attention.num_kv_heads, attention.head_dim)
            v = v.reshape(tokens, width, attention.num_kv_heads, attention.head_dim)
            real_output = attention.attn(
                q[:, 0].reshape(tokens, -1),
                k[:, 0].reshape(tokens, -1),
                v[:, 0].reshape(tokens, -1),
            )
            if metadata is None:
                prediction_output = torch.zeros_like(q[:, 1:])
            else:
                actual = metadata[attention.attn.layer_name]
                prediction_output = prediction_attention(
                    q[:, 1:],
                    k[:, 1:],
                    v[:, 1:],
                    attention.attn.kv_cache,
                    actual.block_table,
                    positions,
                    request_ids,
                )
            joined = torch.cat(
                (
                    real_output.reshape(
                        tokens, 1, attention.num_heads, attention.head_dim
                    ),
                    prediction_output,
                ),
                1,
            ).reshape(tokens * width, -1)
            x, _ = attention.o_proj(joined)
            x, residual = layer.post_attention_layernorm(x, residual)
            x = layer.mlp(x)
        x, _ = self.model.norm(x, residual)
        prediction_hidden = x.reshape(tokens, width, -1)[:, 1]
        return prediction_hidden.contiguous()
