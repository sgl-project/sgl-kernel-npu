"""Reference for uniform speculative inputs."""

import torch


def build_uniform_verify_window(indices, table, prefixes, bonus, positions, anchors):
    columns = torch.arange(positions.shape[1], dtype=torch.int64, device=table.device)
    offsets = prefixes.long()[:, None] + columns
    rows = indices.long()[:, None]
    valid = (
        (rows >= 0)
        & (rows < table.shape[0])
        & (offsets >= 0)
        & (offsets < table.shape[1])
    )
    slots = table[
        rows.clamp(0, table.shape[0] - 1), offsets.clamp(0, table.shape[1] - 1)
    ]
    positions.copy_(offsets)
    anchors[:, 0].copy_(bonus)
    return slots.masked_fill(~valid, 0).reshape(-1)
