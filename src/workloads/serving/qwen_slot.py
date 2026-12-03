"""Single-horizon eager SPS on the pinned vLLM runtime's real-only KV cache."""

from functools import partial

import torch
from torch import nn
from vllm.model_executor.models.qwen3_sps import Qwen3SPSForCausalLM


def route_prediction(projection, module, inputs, result):
    packed, bias = result
    slot = projection(inputs[0][1::2])
    # q_sps replaces only the leading Q channels, qkv_sps all channels.
    packed[1::2, : slot.shape[-1]] = slot
    return packed, bias


class SlotQwen3ForCausalLM(Qwen3SPSForCausalLM):
    def __init__(self, *, vllm_config, prefix=""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        mode = self.config.slot_mode
        if mode not in {"q_sps", "qkv_sps"} or self.config.sps_horizons != 1:
            raise ValueError("Unsupported slot configuration")
        self.slot_weights = nn.ModuleList()
        for layer in self.model.layers:
            attention = layer.self_attn
            width = attention.q_size + (
                2 * attention.kv_size if mode == "qkv_sps" else 0
            )
            projection = nn.Linear(self.config.hidden_size, width, bias=False)
            self.slot_weights.append(projection)
            attention.qkv_proj.register_forward_hook(
                partial(route_prediction, projection)
            )
