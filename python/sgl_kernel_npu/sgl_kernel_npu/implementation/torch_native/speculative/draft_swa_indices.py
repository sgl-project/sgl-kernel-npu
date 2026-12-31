"""Independent PyTorch reference for build_draft_swa_slots."""

import torch

from ...utils.draft_swa_args import DraftSWAReplay, validate_draft_swa_inputs


def _gather_1d(tensor, index, mask, default):
    """Gather ``tensor[index]`` with masked defaults and no out-of-range reads."""
    if tensor.numel() == 0:
        return torch.full(
            index.shape, default, dtype=tensor.dtype, device=tensor.device
        )
    safe_index = torch.where(mask, index, torch.zeros_like(index))
    safe_index = safe_index.clamp(min=0, max=tensor.numel() - 1)
    values = tensor[safe_index]
    return torch.where(mask, values, torch.full_like(values, default))


def build_draft_swa_slots(
    seq_lens: torch.Tensor,
    req_pool_indices: torch.Tensor,
    valid_from: torch.Tensor | None,
    page_table: torch.Tensor,
    slots_out: torch.Tensor,
    lengths_out: torch.Tensor,
    *,
    window: int,
    draft_width: int,
    page_size: int,
    ring_size: int = 0,
    replay: DraftSWAReplay | None = None,
) -> None:
    """Reference implementation matching the Triton build_draft_swa_slots kernel."""
    validate_draft_swa_inputs(
        seq_lens,
        req_pool_indices,
        valid_from,
        page_table,
        slots_out,
        lengths_out,
        window=window,
        draft_width=draft_width,
        page_size=page_size,
        ring_size=ring_size,
        replay=replay,
        require_npu=False,
    )
    if slots_out.shape[0] == 0:
        return

    queries = int(slots_out.shape[0])
    sparse_width = int(slots_out.shape[-1])
    num_requests = (queries + draft_width - 1) // draft_width
    device = seq_lens.device
    query = torch.arange(queries, device=device, dtype=torch.int64)
    request = query // int(draft_width)
    batch_size = int(seq_lens.numel()) if replay is None else replay.live_requests
    live = request < int(batch_size)
    prefix_len = _gather_1d(seq_lens.to(torch.int32), request, live, 0)
    start = (prefix_len - int(window)).clamp(min=0).to(torch.int32)

    request_slot = None
    if replay is not None:
        request_slot = req_pool_indices.to(torch.int64)[request]
        pos = replay.positions.to(torch.int64)[query]
        swa_values = request_slot * int(ring_size) + torch.remainder(
            pos, int(ring_size)
        )
        replay.swa_loc[:queries].copy_(swa_values.to(replay.swa_loc.dtype))
        first = (query % int(draft_width)) == 0
        first_requests = request[first]
        if replay.final_seq_lens is None:
            live_len = prefix_len[first]
            final_len = live_len + int(draft_width)
        else:
            final_len = replay.final_seq_lens.to(torch.int32)[first_requests]
            live_len = seq_lens.to(torch.int32)[first_requests]
        actual = torch.maximum(
            torch.where(live_len > 0, final_len, live_len),
            torch.ones_like(live_len),
        )
        replay.actual_seq_lengths_kv[:num_requests].copy_(
            actual.to(replay.actual_seq_lengths_kv.dtype)
        )
        if replay.cycle_state is not None:
            cycle = request_slot[first].to(torch.int32)
            replay.cycle_state[:num_requests].copy_(cycle.to(replay.cycle_state.dtype))

    pool_slot = None
    if ring_size > 0 or valid_from is not None:
        pool_slot = _gather_1d(req_pool_indices, request, live, 0)
    if valid_from is not None:
        floor_index = pool_slot.to(torch.int64)
        floor_mask = live & (floor_index >= 0) & (floor_index < int(valid_from.numel()))
        floor = _gather_1d(valid_from.to(torch.int32), floor_index, floor_mask, 0)
        start = torch.maximum(start, floor)

    window_len = (prefix_len - start).clamp(min=0)
    length = torch.where(
        prefix_len > 0,
        window_len + int(draft_width),
        torch.zeros_like(window_len),
    ).to(torch.int32)
    columns = torch.arange(sparse_width, device=device, dtype=torch.int64)
    position = torch.where(
        columns.unsqueeze(0) < window_len.unsqueeze(1),
        start.unsqueeze(1) + columns.unsqueeze(0),
        prefix_len.unsqueeze(1) + columns.unsqueeze(0) - window_len.unsqueeze(1),
    )
    valid = columns.unsqueeze(0) < length.unsqueeze(1)
    if ring_size > 0:
        slot = (
            pool_slot.to(torch.int32).unsqueeze(1) * int(ring_size)
            + torch.remainder(position, int(ring_size))
        ).to(torch.int32)
        physical = torch.where(
            valid & (pool_slot >= 0).unsqueeze(1),
            slot,
            torch.full_like(slot, -1),
        )
    else:
        num_pages = int(page_table.shape[1])
        valid = valid & (position < num_pages * int(page_size))
        logical_page = position // int(page_size)
        load_mask = valid & (logical_page < num_pages)
        if int(page_table.shape[0]) > 0 and int(page_table.shape[1]) > 0:
            zero_index = torch.zeros((), dtype=torch.int64, device=device)
            safe_request = torch.where(load_mask, request.unsqueeze(1), zero_index)
            safe_page = torch.where(load_mask, logical_page, zero_index)
            page_values = page_table[safe_request, safe_page]
            page = torch.where(load_mask, page_values, torch.full_like(page_values, -1))
        else:
            page = torch.full(
                (queries, sparse_width),
                -1,
                dtype=page_table.dtype,
                device=device,
            )
        physical = torch.where(
            page >= 0,
            page.to(torch.int64) * int(page_size)
            + torch.remainder(position, int(page_size)),
            torch.full_like(position, -1),
        )

    slots_out.view(queries, sparse_width).copy_(physical.to(slots_out.dtype))
    lengths_out.view(queries).copy_(length.to(lengths_out.dtype))


__all__ = ["build_draft_swa_slots"]
