"""Triton-Ascend implementation of DeepSeek-V4.1 request-window layout metadata."""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

from ..utils.triton_utils import get_device_properties


@triton.jit(do_not_specialize=["n", "padded", "history_rows", "groups"])
def _window_layout_queries_kernel(
    req_ptr,
    pos_ptr,
    floor_ptr,
    group_ptr,
    first_ptr,
    last_ptr,
    starts_ptr,
    out_req_ptr,
    out_pos_ptr,
    write_ptr,
    indices_ptr,
    lengths_ptr,
    commit_ptr,
    n,
    padded,
    history_rows,
    groups,
    WINDOW: tl.constexpr,
    CAPACITY: tl.constexpr,
    RS: tl.constexpr,
    PS: tl.constexpr,
    FS: tl.constexpr,
    HAS_FLOOR: tl.constexpr,
    W: tl.constexpr,
    NUM_CORES: tl.constexpr,
):
    """Fill query indices, write locations, lengths, commit mask, and group starts."""
    pid = tl.program_id(0)
    lookback = tl.arange(0, W).to(tl.int64)
    in_win = lookback < WINDOW

    for row in range(pid, padded, NUM_CORES):
        row64 = row.to(tl.int64)
        tl.store(write_ptr + row64, (history_rows.to(tl.int64) + row64).to(tl.int32))
        if row < n:
            req_v = tl.load(req_ptr + row64 * RS).to(tl.int64)
            pos_v = tl.load(pos_ptr + row64 * PS).to(tl.int64)
            grp = tl.load(group_ptr + row64).to(tl.int64)
            first_r = tl.load(first_ptr + row64).to(tl.int64)
            last_r = tl.load(last_ptr + row64).to(tl.int64)
            if row64 == first_r:
                if grp < groups:
                    tl.store(starts_ptr + grp, row64)

            first_pos = pos_v - (row64 - first_r)
            seen = pos_v - lookback
            valid = in_win & (seen >= 0)
            if HAS_FLOOR:
                floor_v = tl.load(floor_ptr + row64 * FS).to(tl.int64)
                valid = valid & (seen >= floor_v)
            old_loc = grp * WINDOW + seen - (first_pos - WINDOW)
            new_loc = history_rows.to(tl.int64) + first_r + seen - first_pos
            loc = tl.where(seen < first_pos, old_loc, new_loc)

            tl.store(
                indices_ptr + row64 * WINDOW + lookback,
                tl.where(valid, loc, -1).to(tl.int32),
                mask=in_win,
            )
            tl.store(out_req_ptr + row64, req_v)
            tl.store(out_pos_ptr + row64, pos_v)
            tl.store(lengths_ptr + row64, tl.sum(valid.to(tl.int32), axis=0))
            tl.store(commit_ptr + row64, (last_r - row64) < CAPACITY)
        else:
            tl.store(
                indices_ptr + row64 * WINDOW + lookback,
                tl.full((W,), -1, dtype=tl.int32),
                mask=in_win,
            )
            tl.store(out_req_ptr + row64, row64 * 0)
            tl.store(out_pos_ptr + row64, row64 * 0)
            tl.store(lengths_ptr + row64, row * 0)
            tl.store(commit_ptr + row64, row < 0)


@triton.jit(do_not_specialize=["history_rows", "zero_row"])
def _window_layout_history_kernel(
    req_ptr,
    pos_ptr,
    floor_ptr,
    last_ptr,
    starts_ptr,
    hist_req_ptr,
    hist_pos_ptr,
    hist_loc_ptr,
    hist_valid_ptr,
    hist_src_ptr,
    history_rows,
    zero_row,
    WINDOW: tl.constexpr,
    CAPACITY: tl.constexpr,
    RS: tl.constexpr,
    PS: tl.constexpr,
    FS: tl.constexpr,
    HAS_FLOOR: tl.constexpr,
    BLOCK: tl.constexpr,
    NUM_CORES: tl.constexpr,
):
    """Fill per-group history staging slots and source ring rows."""
    pid = tl.program_id(0)
    num_blocks = tl.cdiv(history_rows, BLOCK)
    offsets = tl.arange(0, BLOCK).to(tl.int64)

    for block_id in range(pid, num_blocks, NUM_CORES):
        row = block_id.to(tl.int64) * BLOCK + offsets
        mask = row < history_rows
        start = tl.load(starts_ptr + row // WINDOW, mask=mask, other=-1).to(tl.int64)
        live = mask & (start >= 0)
        end = tl.load(last_ptr + start, mask=live, other=0).to(tl.int64)
        req_v = tl.load(req_ptr + end * RS, mask=live, other=0).to(tl.int64)
        end_pos = tl.load(pos_ptr + end * PS, mask=live, other=0).to(tl.int64)
        first_pos = end_pos - end + tl.maximum(start, 0)
        h_pos = first_pos - WINDOW + (row % WINDOW)
        valid = live & (h_pos >= 0)
        if HAS_FLOOR:
            floor_v = tl.load(floor_ptr + end * FS, mask=live, other=0).to(tl.int64)
            valid = valid & (h_pos >= floor_v)
        # Guard modulo against negative positions so C/Python remainder never diverges.
        pos_mod = tl.where(valid, h_pos % CAPACITY, 0)
        src = tl.where(valid, req_v * CAPACITY + pos_mod, zero_row.to(tl.int64))
        tl.store(hist_req_ptr + row, req_v, mask=mask)
        tl.store(hist_pos_ptr + row, h_pos, mask=mask)
        tl.store(hist_loc_ptr + row, row, mask=mask)
        tl.store(hist_valid_ptr + row, valid, mask=mask)
        tl.store(hist_src_ptr + row, src, mask=mask)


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
    """Build WindowLayout fields in two vector-core Triton-Ascend kernels."""
    n = pos.numel()
    padded = max(n, padded_rows or n)
    groups = n if num_groups is None else int(num_groups)
    history_rows = groups * window
    device = pos.device

    def empty(shape, dtype=torch.int64):
        return torch.empty(shape, dtype=dtype, device=device)

    out_req = empty((padded,))
    out_pos = empty((padded,))
    write = empty((padded,), torch.int32)
    indices = empty((padded, window), torch.int32)
    lengths = empty((padded,), torch.int32)
    commit = empty((padded,), torch.bool)
    starts = torch.full((groups,), -1, dtype=torch.int64, device=device)
    hist_req = empty((history_rows,))
    hist_pos = empty((history_rows,))
    hist_loc = empty((history_rows,))
    hist_valid = empty((history_rows,), torch.bool)
    hist_src = empty((history_rows,))

    group = group.contiguous()
    first = first.contiguous()
    last = last.contiguous()
    floor_arg = floor if floor is not None else pos
    strides = (req.stride(0), pos.stride(0), floor_arg.stride(0))
    num_vector_cores = get_device_properties()[1]
    q_programs = max(1, min(padded, num_vector_cores))

    _window_layout_queries_kernel[(q_programs,)](
        req,
        pos,
        floor_arg,
        group,
        first,
        last,
        starts,
        out_req,
        out_pos,
        write,
        indices,
        lengths,
        commit,
        n,
        padded,
        history_rows,
        groups,
        WINDOW=window,
        CAPACITY=capacity,
        RS=strides[0],
        PS=strides[1],
        FS=strides[2],
        HAS_FLOOR=floor is not None,
        W=triton.next_power_of_2(window),
        NUM_CORES=q_programs,
    )
    if history_rows > 0:
        hist_block = 128
        h_programs = max(
            1, min(triton.cdiv(history_rows, hist_block), num_vector_cores)
        )
        _window_layout_history_kernel[(h_programs,)](
            req,
            pos,
            floor_arg,
            last,
            starts,
            hist_req,
            hist_pos,
            hist_loc,
            hist_valid,
            hist_src,
            history_rows,
            zero_row,
            WINDOW=window,
            CAPACITY=capacity,
            RS=strides[0],
            PS=strides[1],
            FS=strides[2],
            HAS_FLOOR=floor is not None,
            BLOCK=hist_block,
            NUM_CORES=h_programs,
        )
    return dict(
        req=out_req,
        pos=out_pos,
        write_loc=write,
        indices=indices,
        lengths=lengths,
        history_req=hist_req,
        history_pos=hist_pos,
        history_loc=hist_loc,
        history_valid=hist_valid,
        history_src=hist_src,
        commit_mask=commit,
        size=history_rows + padded,
    )


@triton.jit(do_not_specialize=["rows", "bs", "num_slots", "sink_row"])
def _direct_window_layout_kernel(
    slots_ptr,
    row_req_ptr,
    pos_ptr,
    floor_ptr,
    live_ptr,
    live_req_ptr,
    write_ptr,
    indices_ptr,
    lengths_ptr,
    ring_pt_ptr,
    rows,
    bs,
    num_slots,
    sink_row,
    WINDOW: tl.constexpr,
    CAPACITY: tl.constexpr,
    RING_PAGES: tl.constexpr,
    SS: tl.constexpr,
    RS: tl.constexpr,
    PS: tl.constexpr,
    FS: tl.constexpr,
    LS: tl.constexpr,
    LRS: tl.constexpr,
    HAS_FLOOR: tl.constexpr,
    HAS_LIVE: tl.constexpr,
    HAS_LIVE_REQ: tl.constexpr,
    W: tl.constexpr,
    P_BLOCK: tl.constexpr,
    NUM_CORES: tl.constexpr,
):
    """Fill direct-ring write slots, sparse indices, lengths, and page table."""
    pid = tl.program_id(0)
    lookback = tl.arange(0, W).to(tl.int64)
    in_win = lookback < WINDOW
    max_slot = num_slots.to(tl.int64) - 1

    for row in range(pid, rows, NUM_CORES):
        row64 = row.to(tl.int64)
        pos_v = tl.load(pos_ptr + row64 * PS).to(tl.int64)
        req_v = tl.load(row_req_ptr + row64 * RS).to(tl.int64)
        seen = pos_v - lookback
        valid = in_win & (seen >= 0)
        if HAS_FLOOR:
            floor_v = tl.load(floor_ptr + row64 * FS).to(tl.int64)
            valid = valid & (seen >= floor_v)
        if HAS_LIVE:
            is_live = tl.load(live_ptr + row64 * LS) != 0
            valid = valid & is_live
        # Guard modulo against negative positions so C/Python remainder never diverges.
        seen_mod = tl.where(valid, seen % CAPACITY, 0)
        tl.store(
            indices_ptr + row64 * WINDOW + lookback,
            tl.where(valid, seen_mod, -1).to(tl.int32),
            mask=in_win,
        )
        tl.store(lengths_ptr + row64, tl.sum(valid.to(tl.int32), axis=0))

        safe_req = tl.minimum(tl.maximum(req_v, 0), max_slot)
        rem = pos_v % CAPACITY
        pos_mod = tl.where(rem < 0, rem + CAPACITY, rem)
        wloc = safe_req * CAPACITY + pos_mod
        if HAS_LIVE:
            wloc = tl.where(is_live, wloc, sink_row.to(tl.int64))
        tl.store(write_ptr + row64, wloc.to(tl.int32))

    p_offsets = tl.arange(0, P_BLOCK).to(tl.int64)
    for req_idx in range(pid, bs, NUM_CORES):
        req_idx64 = req_idx.to(tl.int64)
        slot_v = tl.load(slots_ptr + req_idx64 * SS).to(tl.int64)
        if HAS_LIVE_REQ:
            req_live = tl.load(live_req_ptr + req_idx64 * LRS) != 0
            slot_v = tl.where(req_live, slot_v, 0)
        safe_slot = tl.minimum(tl.maximum(slot_v, 0), max_slot).to(tl.int32)
        base_page = safe_slot * RING_PAGES
        for col_start in range(0, RING_PAGES, P_BLOCK):
            cols = col_start + p_offsets
            p_mask = cols < RING_PAGES
            tl.store(
                ring_pt_ptr + req_idx64 * RING_PAGES + cols,
                base_page + cols.to(tl.int32),
                mask=p_mask,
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
    """Build direct-ring request-window layout fields in one Triton-Ascend kernel."""
    rows = pos.numel()
    bs = slots.numel()
    ring_pages = capacity // page_size
    device = pos.device

    write_loc = torch.empty((rows,), dtype=torch.int32, device=device)
    indices = torch.empty((rows, window), dtype=torch.int32, device=device)
    lengths = torch.empty((rows,), dtype=torch.int32, device=device)
    ring_page_table = torch.empty((bs, ring_pages), dtype=torch.int32, device=device)

    floor_arg = floor if floor is not None else pos
    live_u8 = (
        live.view(torch.uint8)
        if (live is not None and live.dtype == torch.bool)
        else (live if live is not None else pos)
    )
    live_req_u8 = (
        live_req.view(torch.uint8)
        if (live_req is not None and live_req.dtype == torch.bool)
        else (live_req if live_req is not None else slots)
    )
    num_vector_cores = get_device_properties()[1]
    programs = max(1, min(max(rows, bs), num_vector_cores))
    p_block = min(max(16, triton.next_power_of_2(ring_pages)), 128)

    _direct_window_layout_kernel[(programs,)](
        slots,
        row_req,
        pos,
        floor_arg,
        live_u8,
        live_req_u8,
        write_loc,
        indices,
        lengths,
        ring_page_table,
        rows,
        bs,
        num_slots,
        sink_row,
        WINDOW=window,
        CAPACITY=capacity,
        RING_PAGES=ring_pages,
        SS=slots.stride(0),
        RS=row_req.stride(0),
        PS=pos.stride(0),
        FS=floor_arg.stride(0),
        LS=live_u8.stride(0),
        LRS=live_req_u8.stride(0),
        HAS_FLOOR=floor is not None,
        HAS_LIVE=live is not None,
        HAS_LIVE_REQ=live_req is not None,
        W=max(16, triton.next_power_of_2(window)),
        P_BLOCK=p_block,
        NUM_CORES=programs,
    )
    return dict(
        write_loc=write_loc,
        indices=indices,
        lengths=lengths,
        ring_page_table=ring_page_table,
    )
