"""Single-horizon SPS on the pinned vLLM runtime's real-only KV cache.

The engine scores the slot path, as in the fork. Speculative decoding is not
served from here: it drafts through `qwen_slot_anchored`, from a group anchored
on the pending token.
"""

from functools import partial

from torch import nn
from vllm.model_executor.models.qwen3_sps import Qwen3SPSForCausalLM

from workloads.serving.slot_route import bidirectional_slots, route_prediction


class SlotQwen3ForCausalLM(Qwen3SPSForCausalLM):
    def __init__(self, *, vllm_config, prefix=""):
        if vllm_config.speculative_config is not None:
            raise ValueError(
                "The fused speculative loop is retired; "
                "draft with AnchoredSlotQwen3ForCausalLM"
            )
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
