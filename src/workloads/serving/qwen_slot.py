"""Eager SPS on the pinned vLLM runtime's real-only KV cache, width-generic.

Single-horizon exports keep the fork's semantics (the engine scores the slot
path). Multi-horizon exports serve the frozen-backbone design: the real rows
carry the bitwise base computation and their hidden feeds the verifier
logits, while the slot rows draft through the SPSProposer. A `slot_mask` of
`bidirectional` lets the slot rows read one another, as they were trained.
"""

from functools import partial

import torch
from torch import nn
from vllm.forward_context import get_forward_context
from vllm.model_executor.models.qwen3_sps import Qwen3SPSForCausalLM
from vllm.v1.attention.backends.triton_attn import TritonAttentionMetadata
from vllm.v1.attention.ops.sps_prediction import sps_prediction_attention

from workloads.serving.slot_route import bidirectional_slots, route_prediction


class SlotQwen3ForCausalLM(Qwen3SPSForCausalLM):
    def __init__(self, *, vllm_config, prefix=""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        mode = self.config.slot_mode
        if mode not in {"q_sps", "qkv_sps"} or self.config.sps_horizons < 1:
            raise ValueError("Unsupported slot configuration")
        self.bidirectional = bidirectional_slots(self.config)
        self.slot_weights = nn.ModuleList()
        for layer in self.model.layers:
            attention = layer.self_attn
            width = attention.q_size + (
                2 * attention.kv_size if mode == "qkv_sps" else 0
            )
            projection = nn.Linear(self.config.hidden_size, width, bias=False)
            self.slot_weights.append(projection)
            attention.qkv_proj.register_forward_hook(
                partial(route_prediction, projection, self)
            )

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        if self.sps_horizons == 1:
            return super().forward(
                input_ids, positions, intermediate_tensors, inputs_embeds
            )
        # Mirrors the pinned fork forward, but returns the real-row hidden:
        # the verifier logits are the base model's by construction, while the
        # slot rows stay in sps_hidden for the SPSProposer.
        if intermediate_tensors is not None or inputs_embeds is not None:
            raise ValueError("SPS supports text input_ids only")
        tokens = input_ids.shape[0]
        n = self.sps_horizons
        width = n + 1
        real = self.model.embed_input_ids(input_ids)
        predictions = self.sps_prediction_embeddings[:n].to(real.dtype)
        x = torch.cat(
            (real[:, None], predictions[None].expand(tokens, -1, -1)), 1
        ).flatten(0, 1)
        rope_positions = (
            positions[:, None] + torch.arange(width, device=positions.device)[None]
        ).flatten()
        metadata = get_forward_context().attn_metadata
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
            q = attention.q_norm(
                q.reshape(-1, attention.num_heads, attention.head_dim)
            ).reshape(q.shape)
            k = attention.k_norm(
                k.reshape(-1, attention.num_kv_heads, attention.head_dim)
            ).reshape(k.shape)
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
                assert isinstance(actual, TritonAttentionMetadata)
                prediction_output = sps_prediction_attention(
                    q[:, 1:],
                    k[:, 1:],
                    v[:, 1:],
                    attention.attn.kv_cache,
                    actual.block_table,
                    positions,
                    bidirectional=self.bidirectional,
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
        hidden = x.reshape(tokens, width, -1)
        # Same buffer contract as the pinned fork: every captured shape writes
        # the persistent buffers, so graph replays cannot leak stale states.
        self.sps_hidden[:tokens].copy_(hidden[:, 1:])
        self.sps_positions[:tokens].copy_(positions)
        return hidden[:, 0].contiguous()
