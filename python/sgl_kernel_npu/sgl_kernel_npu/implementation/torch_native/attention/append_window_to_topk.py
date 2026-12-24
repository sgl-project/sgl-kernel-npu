"""Independent tensorized reference for append_window_to_topk.

No Python loop over query rows and no host synchronization, so this doubles as
the tensorized PyTorch performance baseline for the fused kernel.
"""

import torch


def append_window_to_topk(
    topk_slots: torch.Tensor,
    seq_lens: torch.Tensor,
    page_table: torch.Tensor,
    *,
    window: int,
    page_size: int,
    alignment: int,
    page_rows: torch.Tensor | None = None,
    ragged_offsets: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(slots, lengths)`` for ``top-k + last window`` per query row."""
    num_rows, topk = topk_slots.shape
    live_rows = seq_lens.numel()
    out_width = (topk + window + alignment - 1) // alignment * alignment
    device = topk_slots.device
    out = torch.full((num_rows, out_width), -1, dtype=torch.int32, device=device)
    lengths = torch.zeros(num_rows, dtype=torch.int32, device=device)
    if num_rows == 0:
        return out, lengths

    # Per-query visible length; graph-padding rows past the live set stay zero.
    live_len = torch.zeros(num_rows, dtype=torch.int32, device=device)
    live_len[:live_rows] = seq_lens.to(torch.int32).clamp(min=0)
    topk_len = (live_len - window).clamp(min=0, max=topk)
    window_len = live_len.clamp(max=window)
    end = topk_len + window_len
    lengths[:] = end
    if live_rows == 0:
        return out, lengths

    # Copy the historical top-k slots into the first ``topk_len`` columns.
    topk_cols = torch.arange(topk, dtype=torch.int32, device=device)
    out[:, :topk] = torch.where(
        topk_cols.unsqueeze(0) < topk_len.unsqueeze(1), topk_slots, -1
    )

    # Build the window slots and place them directly after the prefix. The
    # invalid tail is written as -1, which is also what the padding requires.
    offsets = torch.arange(window, dtype=torch.int32, device=device).unsqueeze(0)
    valid_window = offsets < window_len.unsqueeze(1)
    positions = (live_len - window_len).unsqueeze(1) + offsets
    if ragged_offsets is not None:
        origin = torch.zeros(num_rows, dtype=torch.int32, device=device)
        origin[:live_rows] = ragged_offsets[:live_rows].to(torch.int32)
        window_slots = origin.unsqueeze(1) + positions
    else:
        if page_rows is not None:
            page_row = torch.zeros(num_rows, dtype=torch.int64, device=device)
            page_row[:live_rows] = page_rows[:live_rows].to(torch.int64)
        else:
            page_row = torch.arange(num_rows, dtype=torch.int64, device=device)
        # Padding rows are ignored through ``valid_window``; clamping keeps the
        # gather in bounds without reading any of their logical positions.
        page_row.clamp_(0, max(page_table.shape[0] - 1, 0))
        logical_page = (positions // page_size).to(torch.int64)
        logical_page.clamp_(0, max(page_table.shape[1] - 1, 0))
        physical_page = page_table.to(torch.int64)[page_row.unsqueeze(1), logical_page]
        window_slots = (physical_page * page_size + positions % page_size).to(
            torch.int32
        )

    window_cols = (topk_len.unsqueeze(1) + offsets).to(torch.int64)
    out.scatter_(1, window_cols, torch.where(valid_window, window_slots, -1))
    return out, lengths
