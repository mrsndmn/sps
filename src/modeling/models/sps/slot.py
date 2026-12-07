"""Independent dense projections on odd (prediction) positions only."""

from copy import deepcopy

import torch
from torch import nn


class SlotProjection(nn.Module):
    def __init__(self, original, width=2):
        super().__init__()
        self.real = original
        self.slot = deepcopy(original).requires_grad_(True)
        self.width = width

    def forward(self, x):
        width = self.width
        real_positions = torch.arange(x.shape[1], device=x.device) % width == 0
        real = self.real(x[:, real_positions])
        slot = self.slot(x[:, ~real_positions])
        # Buffer follows the projection output dtype, not the input: under
        # autocast the linears emit BF16 while Qwen hidden states stay FP32.
        output = torch.empty(
            (*x.shape[:-1], self.real.out_features),
            dtype=real.dtype,
            device=x.device,
        )
        output[:, real_positions] = real
        output[:, ~real_positions] = slot
        return output


def attach_slot_projections(model, mode, width=2):
    if (
        mode not in {"q_sps", "qkv_sps"}
        or model.config.model_type != "qwen3"
        or not model.sps
    ):
        raise ValueError("Expected a supported Qwen3 SPS projection mode")
    model.set_stage(True)
    for layer in model.backbone.model.layers:
        attention = layer.self_attn
        for name in ("q_proj",) if mode == "q_sps" else ("q_proj", "k_proj", "v_proj"):
            setattr(attention, name, SlotProjection(getattr(attention, name), width))
