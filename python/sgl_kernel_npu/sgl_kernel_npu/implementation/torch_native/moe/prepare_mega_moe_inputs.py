"""Torch reference for MegaMoE input preparation."""

import torch
import torch.nn.functional as functional


def prepare_mega_moe_inputs(
    hidden_states, topk_ids, topk_weights, capacity, weight_scale
):
    tokens, top_k = topk_ids.shape
    output_rows = max(1, tokens) if capacity is None else capacity
    indices = topk_ids.int()
    weights = topk_weights.float()
    active = (indices >= 0).all(dim=1) & (weights != 0).any(dim=1)
    dummy = torch.arange(top_k, dtype=torch.int32, device=topk_ids.device)
    indices = torch.where(active[:, None], indices, dummy)
    weights = torch.where(active[:, None], weights * weight_scale, 0)
    if capacity is None:
        hidden_states = torch.where(active[:, None], hidden_states, 0)
    padding = output_rows - tokens
    if padding:
        hidden_states = functional.pad(hidden_states, (0, 0, 0, padding))
        indices = torch.cat([indices, dummy.expand(padding, -1)])
        weights = functional.pad(weights, (0, 0, 0, padding))
        active = torch.cat([active, active.new_zeros(padding)])
    mask = None if capacity is None else active.to(torch.int8)
    return hidden_states.contiguous(), indices, weights, mask
