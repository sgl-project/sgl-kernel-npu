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
