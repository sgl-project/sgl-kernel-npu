"""PyTorch reference for DeepSeek-V4.1 request-window layout metadata."""

from __future__ import annotations

from typing import Optional

import torch


def build_request_window_layout(
    req: torch.Tensor,
    pos: torch.Tensor,
    group: torch.Tensor,
    first: torch.Tensor,
    last: torch.Tensor,
    *,
    zero_row: int,
    window: int = 128,
    capacity: int = 256,
    floor: Optional[torch.Tensor] = None,
    num_groups: Optional[int] = None,
    padded_rows: Optional[int] = None,
) -> dict:
    """Reference implementation matching the Triton-Ascend layout kernel."""
    n = pos.numel()
    req = req.to(torch.int64)
    pos = pos.to(torch.int64)
    group = group.to(torch.int64)
    first = first.to(torch.int64)
    last = last.to(torch.int64)
    device = pos.device
    groups = n if num_groups is None else int(num_groups)
    offset = torch.arange(n, dtype=torch.int64, device=device)
    first_pos = pos - (offset - first)
    history_rows = groups * window

    write_loc = (history_rows + offset).to(torch.int32)
    lookback = torch.arange(window, dtype=torch.int64, device=device)
    seen_pos = pos[:, None] - lookback
    old = seen_pos < first_pos[:, None]
    old_loc = group[:, None] * window + (seen_pos - (first_pos[:, None] - window))
    new_loc = history_rows + first[:, None] + seen_pos - first_pos[:, None]
    valid = seen_pos >= 0
    if floor is not None:
        floor = floor.to(torch.int64)
        valid &= seen_pos >= floor[:, None]
    indices = torch.where(valid, torch.where(old, old_loc, new_loc), -1).to(torch.int32)
    lengths = valid.sum(-1).to(torch.int32)

    in_bounds = group < groups
    g_idx = group[in_bounds]
    g_req = torch.zeros(groups, dtype=torch.int64, device=device).scatter_(
        0, g_idx, req[in_bounds]
    )
    g_first = torch.zeros(groups, dtype=torch.int64, device=device).scatter_(
        0, g_idx, first_pos[in_bounds]
    )
    g_live = torch.zeros(groups, dtype=torch.bool, device=device).scatter_(
        0, g_idx, torch.ones_like(g_idx, dtype=torch.bool)
    )
    history_pos = (g_first[:, None] - window + lookback[None, :]).flatten()
    history_valid = (history_pos >= 0) & g_live.repeat_interleave(
        window, output_size=history_rows
    )
    if floor is not None:
        g_floor = torch.zeros(groups, dtype=torch.int64, device=device).scatter_(
            0, g_idx, floor[in_bounds]
        )
        history_valid &= history_pos >= g_floor.repeat_interleave(
            window, output_size=history_rows
        )
    history_req = g_req.repeat_interleave(window, output_size=history_rows)
    history_loc = torch.arange(history_rows, dtype=torch.int64, device=device)
    pos_mod = torch.where(history_valid, history_pos % capacity, 0)
    history_src = torch.where(
        history_valid, history_req * capacity + pos_mod, int(zero_row)
    )

    commit_mask = (last - offset) < capacity
    padded = max(n, padded_rows or n)
    if padded > n:
        padding = padded - n
        zeros = req.new_zeros(padding)
        req, pos = torch.cat([req, zeros]), torch.cat([pos, zeros])
        write_loc = torch.cat(
            [
                write_loc,
                torch.arange(
                    history_rows + n,
                    history_rows + padded,
                    dtype=torch.int32,
                    device=device,
                ),
            ]
        )
        indices = torch.cat([indices, indices.new_full((padding, window), -1)])
        lengths = torch.cat([lengths, lengths.new_zeros(padding)])
        commit_mask = torch.cat([commit_mask, commit_mask.new_zeros(padding)])
    return dict(
        req=req,
        pos=pos,
        write_loc=write_loc,
        indices=indices,
        lengths=lengths,
        history_req=history_req,
        history_pos=history_pos,
        history_loc=history_loc,
        history_valid=history_valid,
        history_src=history_src,
        commit_mask=commit_mask,
        size=history_rows + padded,
    )


def build_direct_request_window_layout(
    slots: torch.Tensor,
    row_req: torch.Tensor,
    pos: torch.Tensor,
    *,
    window: int = 128,
    capacity: int = 256,
    page_size: int = 128,
    num_slots: int,
    sink_row: int,
    floor: Optional[torch.Tensor] = None,
    live: Optional[torch.Tensor] = None,
    live_req: Optional[torch.Tensor] = None,
) -> dict:
    """Reference implementation matching the Triton-Ascend direct layout kernel."""
    device = pos.device
    slots = slots.to(torch.int64)
    row_req = row_req.to(torch.int64)
    pos = pos.to(torch.int64)
    lookback = torch.arange(window, dtype=torch.int64, device=device)
    seen_pos = pos[:, None] - lookback[None, :]
    valid = seen_pos >= 0
    if floor is not None:
        valid &= seen_pos >= floor.to(torch.int64)[:, None]
    if live is not None:
        live_b = live.to(torch.bool)
        valid &= live_b[:, None]
    indices = torch.where(valid, seen_pos % capacity, -1).to(torch.int32)
    lengths = valid.sum(-1).to(torch.int32)

    safe_row_req = row_req.clamp(0, num_slots - 1)
    write_loc = safe_row_req * capacity + (pos % capacity)
    if live is not None:
        write_loc = torch.where(live_b, write_loc, int(sink_row))

    ring_pages = capacity // page_size
    pattern = torch.arange(ring_pages, dtype=torch.int32, device=device)
    safe_slots = (
        torch.where(live_req.to(torch.bool), slots, 0)
        if live_req is not None
        else slots
    ).clamp(0, num_slots - 1)
    ring_page_table = (
        safe_slots.to(torch.int32)[:, None] * ring_pages + pattern[None, :]
    )
    return dict(
        write_loc=write_loc.to(torch.int32),
        indices=indices,
        lengths=lengths,
        ring_page_table=ring_page_table,
    )
