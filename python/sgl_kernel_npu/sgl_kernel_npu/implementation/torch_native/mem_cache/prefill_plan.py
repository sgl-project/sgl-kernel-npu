"""PyTorch reference for sparse KV prefill row metadata."""

import torch


def prefill_plan(
    requests,
    lengths,
    table,
    total,
    max_length,
    request_rows,
    context_len,
    *,
    current_metadata=None,
    current_valid=None,
    max_current_width=0,
):
    device = table.device
    lengths = torch.where((requests >= 0) & (lengths > 0), lengths, 0).long()
    ends = lengths.cumsum(0)
    starts = ends - lengths
    destination = torch.arange(total, device=device)
    rows = torch.searchsorted(ends, destination, right=True)
    positions = destination - starts[rows]
    source = table[
        requests[rows].long().clamp(0, request_rows - 1),
        positions.clamp(max=context_len - 1),
    ].long()
    valid = torch.ones_like(destination, dtype=torch.bool)

    mapping = None
    if current_metadata is not None:
        current_start, prefix, extend, width = current_metadata.view(
            4, requests.numel()
        )
        current_src = torch.arange(current_valid.numel(), device=device)
        current_rows = torch.searchsorted(
            current_start + width, current_src, right=True
        )
        local = current_src - current_start[current_rows]
        use_current = (
            (local < extend[current_rows])
            & (requests[current_rows] > 0)
            & current_valid
        )
        current_dst = torch.where(
            use_current, starts[current_rows] + prefix[current_rows] + local, 0
        )
        host_mask = torch.ones_like(valid)
        host_mask[current_dst[use_current]] = False
        mapping = current_src, current_dst, use_current, host_mask
    return source, destination, valid, mapping
