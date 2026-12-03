"""Independent dense projections on odd (prediction) positions only."""

from copy import deepcopy

import torch
from torch import nn


class SlotProjection(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.real = original
        self.slot = deepcopy(original).requires_grad_(True)

    def forward(self, x):
        real = self.real(x[:, ::2])
        slot = self.slot(x[:, 1::2])
        return torch.stack((real, slot), dim=2).flatten(1, 2)


def attach_slot_projections(model, mode):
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
            setattr(attention, name, SlotProjection(getattr(attention, name)))
