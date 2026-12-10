"""Width-generic slot routing hook for the vLLM serving class."""

import torch

MASKS = ("causal", "bidirectional")


def bidirectional_slots(config):
    """Whether the trained slots read every slot of their group, not only earlier ones."""
    mask = getattr(config, "slot_mask", "causal")
    if mask not in MASKS:
        raise ValueError(f"Unsupported slot mask {mask!r}")
    return mask == "bidirectional"


def route_prediction(projection, model, module, inputs, result):
    packed, bias = result
    x = inputs[0]
    # Real rows sit at multiples of the interleaving width; every other row
    # is a prediction slot routed through the trained slot projection.
    width = model.sps_horizons + 1
    slot_positions = torch.arange(x.shape[0], device=x.device) % width != 0
    slot = projection(x[slot_positions])
    # q_sps replaces only the leading Q channels, qkv_sps all channels.
    packed[slot_positions, : slot.shape[-1]] = slot
    return packed, bias
