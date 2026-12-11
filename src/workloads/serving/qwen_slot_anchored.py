"""Two-pass slot drafting: the backbone verifies, one slot group drafts.

Each round has two passes. The verify pass is vLLM's own target forward, so the
frozen backbone keeps its standard path. The draft pass runs in the proposer:
the pending token, not yet encoded, anchors one slot group and reads the
autoregressive cache strictly before itself. Slot j stands on the position of
the token it predicts and reads the cache, the anchor and, as trained, the
earlier slots of its group or all of them. The first draft is therefore slot 1,
conditioned on the anchor; the fused loop could only reuse slots 2..k+1 of the
group before the pending token.

A `qkvon` export also trained an output projection and a query and key norm per
layer. Its slot rows go through those; the anchor row always keeps the frozen
weights, as it does in training.
"""

import torch
from torch import nn
from vllm.forward_context import get_forward_context
from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM
from vllm.v1.attention.backends.triton_attn import TritonAttentionMetadata
from vllm.v1.attention.ops.sps_prediction import (
    sps_prediction_attention,
    validate_sps_context,
)

from workloads.serving.slot_route import bidirectional_slots


class DraftNorm(nn.Module):
    """Weighted RMS norm over one head, as the backbone's query and key norms."""

    def __init__(self, head_dim, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(head_dim))
        self.eps = eps

    def forward(self, x):
        values = x.float()
        scaled = values * torch.rsqrt(values.pow(2).mean(-1, keepdim=True) + self.eps)
        return scaled.to(x.dtype) * self.weight


class AnchoredSlotQwen3ForCausalLM(Qwen3ForCausalLM):
    def __init__(self, *, vllm_config, prefix=""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        if not vllm_config.model_config.enforce_eager or vllm_config.scheduler_config.max_num_seqs != 1:
            raise ValueError("The slot pass runs eagerly for one request")
        mode = self.config.slot_mode
        trainable = getattr(self.config, "slot_trainable", "qkv")
        if mode not in {"q_sps", "qkv_sps"} or self.config.sps_horizons < 1:
            raise ValueError("Unsupported slot configuration")
        if trainable not in {"qkv", "qkvon"} or (trainable == "qkvon" and mode != "qkv_sps"):
            raise ValueError("Unsupported slot configuration")
        self.sps_horizons = self.config.sps_horizons
        self.twinned = trainable == "qkvon"
        self.bidirectional = bidirectional_slots(self.config)
        validate_sps_context(
            vllm_config.model_config.max_model_len,
            self.sps_horizons,
            self.config.max_position_embeddings,
        )
        self.sps_prediction_embeddings = nn.Parameter(
            torch.empty(self.sps_horizons, self.config.hidden_size)
        )
        self.slot_weights = nn.ModuleList()
        self.slot_o_proj = nn.ModuleList()
        self.slot_norms = nn.ModuleList()
        for layer in self.model.layers:
            backend = layer.self_attn.attn
            if type(backend.impl).__name__ != "TritonAttentionImpl":
                raise ValueError("The slot pass reads the Triton KV cache")
            if backend.kv_cache_dtype not in {"auto", "bfloat16", "float16"}:
                raise ValueError("The slot pass requires an unquantized KV cache")
            attention = layer.self_attn
            width = attention.q_size + (
                2 * attention.kv_size if mode == "qkv_sps" else 0
            )
            self.slot_weights.append(
                nn.Linear(self.config.hidden_size, width, bias=False)
            )
            if self.twinned:
                self.slot_o_proj.append(
                    nn.Linear(attention.q_size, self.config.hidden_size, bias=False)
                )
                self.slot_norms.append(
                    nn.ModuleList(
                        DraftNorm(attention.head_dim, self.config.rms_norm_eps)
                        for _ in ("query", "key")
                    )
                )
        self.block_table = None

    def load_weights(self, weights):
        loaded = super().load_weights(weights)
        # The generic loader leaves a parameter untouched when its tensor is
        # missing, which would serve untrained twins.
        trained = {"sps_prediction_embeddings"} | {
            name
            for name, _ in self.named_parameters()
            if name.startswith(("slot_weights.", "slot_o_proj.", "slot_norms."))
        }
        if missing := trained - loaded:
            raise ValueError(f"The export lacks the trained slot tensors {sorted(missing)[:4]}")
        return loaded

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        metadata = get_forward_context().attn_metadata
        if metadata:
            # Pages of the one request. Those before the next pending token stay
            # allocated, so the slot pass reads them after this step.
            actual = metadata[self.model.layers[0].self_attn.attn.layer_name]
            assert isinstance(actual, TritonAttentionMetadata)
            self.block_table = actual.block_table.clone()
        return super().forward(input_ids, positions, intermediate_tensors, inputs_embeds)

    @torch.inference_mode()
    def slot_drafts(self, token, position, count):
        """The draft pass: successors of the pending token at `position`."""
        if self.block_table is None:
            raise RuntimeError("The backbone has encoded no context yet")
        # Slot rows are causal, so a causal group is exact when it is cut at its
        # last read slot; a bidirectional group needs every trained slot.
        slots = self.sps_horizons if self.bidirectional else count
        rows = slots + 1
        device = self.block_table.device
        real = self.model.embed_input_ids(
            torch.tensor([token], dtype=torch.long, device=device)
        )
        predictions = self.sps_prediction_embeddings[:slots].to(real.dtype)
        x = torch.cat((real, predictions), 0)
        positions = position + torch.arange(rows, device=device)
        residual = None
        for index, (projection, layer) in enumerate(
            zip(self.slot_weights, self.model.layers, strict=True)
        ):
            if residual is None:
                residual = x
                normalized = layer.input_layernorm(x)
            else:
                normalized, residual = layer.input_layernorm(x, residual)
            attention = layer.self_attn
            packed, _ = attention.qkv_proj(normalized)
            # The anchor row keeps the frozen projection; slot rows go through
            # the trained one, as `route_prediction` does for the fused loop.
            packed[1:, : projection.out_features] = projection(normalized[1:])
            q, k, v = packed.split(
                [attention.q_size, attention.kv_size, attention.kv_size], -1
            )
            if self.twinned:
                norms = self.slot_norms[index]
                q = self.norm_rows(q, attention.q_norm, norms[0], attention.num_heads)
                k = self.norm_rows(
                    k, attention.k_norm, norms[1], attention.num_kv_heads
                )
            else:
                q = attention.q_norm(
                    q.reshape(-1, attention.num_heads, attention.head_dim)
                ).reshape(q.shape)
                k = attention.k_norm(
                    k.reshape(-1, attention.num_kv_heads, attention.head_dim)
                ).reshape(k.shape)
            q, k = attention.rotary_emb(positions, q, k)
            q = q.reshape(rows, attention.num_heads, attention.head_dim)[None]
            k = k.reshape(rows, attention.num_kv_heads, attention.head_dim)[None]
            v = v.reshape(rows, attention.num_kv_heads, attention.head_dim)[None]
            cache, table, anchor = attention.attn.kv_cache, self.block_table, positions[:1]
            if self.bidirectional:
                # The anchor must not read the slots: its output of the block
                # call is replaced by a call that sees only itself.
                output = sps_prediction_attention(
                    q, k, v, cache, table, anchor,
                    exclude_current=True, bidirectional=True,
                )
                output[:, 0] = sps_prediction_attention(
                    q[:, :1], k[:, :1], v[:, :1], cache, table, anchor,
                    exclude_current=True,
                )[:, 0]
            else:
                output = sps_prediction_attention(
                    q, k, v, cache, table, anchor, exclude_current=True
                )
            attended = output[0].reshape(rows, attention.q_size)
            if self.twinned:
                # Only the keys and values of the anchor row reach the slots, so
                # its own hidden state takes the backbone's output projection.
                x, _ = attention.o_proj(attended[:1])
                x = torch.cat((x, self.slot_o_proj[index](attended[1:])))
            else:
                x, _ = attention.o_proj(attended)
            x, residual = layer.post_attention_layernorm(x, residual)
            x = layer.mlp(x)
        x, _ = self.model.norm(x, residual)
        # Slot j stands on position + j and predicts the token there.
        return self.compute_logits(x[1 : count + 1]).argmax(-1).tolist()

    @staticmethod
    def norm_rows(x, backbone, twin, heads):
        """The anchor row through the backbone norm, the slot rows through the twin."""
        rows = x.reshape(-1, heads, x.shape[-1] // heads)
        return torch.cat((backbone(rows[:1]), twin(rows[1:]))).reshape(x.shape)


class AnchoredSlotProposer:
    def __init__(self, vllm_config):
        self.count = vllm_config.speculative_config.num_speculative_tokens
        if vllm_config.scheduler_config.max_num_seqs != 1:
            raise ValueError("Anchored slot drafting requires one request")
        self.model = None

    def load_model(self, model):
        if not isinstance(model, AnchoredSlotQwen3ForCausalLM):
            raise ValueError("Anchored slot drafting requires the anchored slot target")
        if not 0 < self.count < model.sps_horizons:
            raise ValueError("Requested draft length exceeds the trained horizons")
        self.model = model

    @torch.inference_mode()
    def propose(self, sampled_token_ids, num_tokens_no_spec, token_ids_cpu, **kwargs):
        if len(sampled_token_ids) != 1:
            raise ValueError("Anchored slot drafting requires one request")
        if not sampled_token_ids[0]:
            return [[]]
        if self.model is None:
            raise RuntimeError("Anchored slot drafting has no target")
        # The last sampled token is pending: it anchors the group and has not
        # been encoded, so the cache holds exactly the tokens before it.
        return [
            self.model.slot_drafts(
                sampled_token_ids[0][-1], int(num_tokens_no_spec[0]) - 1, self.count
            )
        ]
