"""Orthrus's two-pass greedy loop on the pinned vLLM runtime.

Each cycle has two passes. The diffusion pass runs in the proposer: the block
of the pending token, its anchor row first, reads the autoregressive KV cache
before that token and every row of its own group. The verify pass is vLLM's
own target forward, so the frozen backbone keeps its standard path.
"""

import torch
from torch import nn
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM
from vllm.v1.attention.backends.triton_attn import TritonAttentionMetadata
from vllm.v1.attention.ops.sps_prediction import sps_prediction_attention

from workloads.evaluation.spec_bench import loadable_name


class OrthrusQwen3ForCausalLM(Qwen3ForCausalLM):
    def __init__(self, *, vllm_config, prefix=""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        if not vllm_config.model_config.enforce_eager or vllm_config.scheduler_config.max_num_seqs != 1:
            raise ValueError("The diffusion pass runs eagerly for one request")
        hidden = self.config.hidden_size
        for layer in self.model.layers:
            attention = layer.self_attn
            attention.draft_q = nn.Linear(hidden, attention.q_size, bias=False)
            attention.draft_k = nn.Linear(hidden, attention.kv_size, bias=False)
            attention.draft_v = nn.Linear(hidden, attention.kv_size, bias=False)
            attention.draft_o = nn.Linear(attention.q_size, hidden, bias=False)
            attention.draft_q_norm = RMSNorm(attention.head_dim, eps=self.config.rms_norm_eps)
            attention.draft_k_norm = RMSNorm(attention.head_dim, eps=self.config.rms_norm_eps)
        self.block_size = self.config.block_size
        self.mask_token_id = self.config.mask_token_id
        self.block_table = None

    def load_weights(self, weights):
        super().load_weights((loadable_name(name), value) for name, value in weights)

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        metadata = get_forward_context().attn_metadata
        if metadata:
            # Pages of the one request. Those before the next pending token
            # stay allocated, so the diffusion pass reads them after this step.
            actual = metadata[self.model.layers[0].self_attn.attn.layer_name]
            assert isinstance(actual, TritonAttentionMetadata)
            self.block_table = actual.block_table.clone()
        return super().forward(input_ids, positions, intermediate_tensors, inputs_embeds)

    @torch.inference_mode()
    def anchor_drafts(self, token, position, count):
        """The diffusion pass: successors of the pending token at `position`."""
        if self.block_table is None:
            raise RuntimeError("The backbone has encoded no context yet")
        rows = self.block_size
        device = self.block_table.device
        ids = torch.full((rows,), self.mask_token_id, dtype=torch.long, device=device)
        ids[0] = token
        positions = position + torch.arange(rows, device=device)
        residual = None
        x = self.model.embed_input_ids(ids)
        for layer in self.model.layers:
            if residual is None:
                residual = x
                normalized = layer.input_layernorm(x)
            else:
                normalized, residual = layer.input_layernorm(x, residual)
            attention = layer.self_attn
            q = attention.draft_q_norm(
                attention.draft_q(normalized).view(rows, attention.num_heads, attention.head_dim)
            )
            k = attention.draft_k_norm(
                attention.draft_k(normalized).view(rows, attention.num_kv_heads, attention.head_dim)
            )
            q, k = attention.rotary_emb(
                positions, q.view(rows, attention.q_size), k.view(rows, attention.kv_size)
            )
            # The anchor sits at `position` and reads the cache strictly before it.
            output = sps_prediction_attention(
                q.view(1, rows, attention.num_heads, attention.head_dim),
                k.view(1, rows, attention.num_kv_heads, attention.head_dim),
                attention.draft_v(normalized).view(1, rows, attention.num_kv_heads, attention.head_dim),
                attention.attn.kv_cache,
                self.block_table,
                positions[:1],
                exclude_current=True,
                bidirectional=True,
            )
            x, residual = layer.post_attention_layernorm(
                attention.draft_o(output[0].reshape(rows, attention.q_size)), residual
            )
            x = layer.mlp(x)
        x, _ = self.model.norm(x, residual)
        # Row i stands at position + i and predicts its successor; the last
        # row has none inside the block.
        return self.compute_logits(x[:count]).argmax(-1).tolist()


class OrthrusProposer:
    def __init__(self, vllm_config):
        self.count = vllm_config.speculative_config.num_speculative_tokens
        if vllm_config.scheduler_config.max_num_seqs != 1:
            raise ValueError("Orthrus drafting requires one request")
        self.model = None

    def load_model(self, model):
        if not isinstance(model, OrthrusQwen3ForCausalLM):
            raise ValueError("Orthrus drafting requires the Orthrus target")
        if not 0 < self.count < model.block_size:
            raise ValueError("Requested draft length exceeds the trained block")
        self.model = model

    @torch.inference_mode()
    def propose(self, sampled_token_ids, num_tokens_no_spec, token_ids_cpu, **kwargs):
        if len(sampled_token_ids) != 1:
            raise ValueError("Orthrus drafting requires one request")
        if not sampled_token_ids[0]:
            return [[]]
        if self.model is None:
            raise RuntimeError("Orthrus drafting has no target")
        # The last sampled token is pending: it anchors the block and has not
        # been encoded, so the cache holds exactly the tokens before it.
        return [
            self.model.anchor_drafts(
                sampled_token_ids[0][-1], int(num_tokens_no_spec[0]) - 1, self.count
            )
        ]
