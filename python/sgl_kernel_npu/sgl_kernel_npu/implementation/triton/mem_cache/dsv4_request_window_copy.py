"""Triton-Ascend kernels for DeepSeek-V4.1 request-window row copy and commit."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from ..utils.triton_utils import get_device_properties


def _flat_row_view(buf: torch.Tensor, *, use_i64: bool) -> torch.Tensor:
    row_bytes = buf.shape[-1] * buf.element_size()
    flat = buf.view(torch.uint8).reshape(-1, row_bytes)
    if use_i64:
        return flat.view(torch.int64)
    return flat


@triton.jit(do_not_specialize=["num_rows", "src_row_stride", "dst_row_stride"])
def _copy_request_window_rows_kernel(
    src_ptr,
    dst_ptr,
    src_loc_ptr,
    dst_loc_ptr,
    num_rows,
    src_row_stride,
    dst_row_stride,
    ROW_WIDTH: tl.constexpr,
    SRC_LOC_STRIDE: tl.constexpr,
    DST_LOC_STRIDE: tl.constexpr,
    COL_BLOCK: tl.constexpr,
    NUM_CORES: tl.constexpr,
):
    """Fused gather-scatter copy of contiguous row payloads over vector cores."""
    pid = tl.program_id(0)
    col_base = tl.arange(0, COL_BLOCK).to(tl.int64)

    for row in range(pid, num_rows, NUM_CORES):
        row64 = row.to(tl.int64)
        s = tl.load(src_loc_ptr + row64 * SRC_LOC_STRIDE).to(tl.int64)
        d = tl.load(dst_loc_ptr + row64 * DST_LOC_STRIDE).to(tl.int64)
        s_off = s * src_row_stride.to(tl.int64)
        d_off = d * dst_row_stride.to(tl.int64)
        for col_start in range(0, ROW_WIDTH, COL_BLOCK):
            cols = col_start + col_base
            mask = cols < ROW_WIDTH
            vals = tl.load(src_ptr + s_off + cols, mask=mask, other=0)
            tl.store(dst_ptr + d_off + cols, vals, mask=mask)


@triton.jit(do_not_specialize=["num_rows", "src_row_stride", "dst_row_stride"])
def _commit_request_window_rows_kernel(
    src_ptr,
    dst_ptr,
    tags_ptr,
    write_loc_ptr,
    req_ptr,
    pos_ptr,
    commit_mask_ptr,
    num_rows,
    src_row_stride,
    dst_row_stride,
    CAPACITY: tl.constexpr,
    ROW_WIDTH: tl.constexpr,
    WRITE_STRIDE: tl.constexpr,
    REQ_STRIDE: tl.constexpr,
    POS_STRIDE: tl.constexpr,
    MASK_STRIDE: tl.constexpr,
    COL_BLOCK: tl.constexpr,
    NUM_CORES: tl.constexpr,
):
    """Copy kept workspace rows into per-request rings and update tags."""
    pid = tl.program_id(0)
    col_base = tl.arange(0, COL_BLOCK).to(tl.int64)

    for row in range(pid, num_rows, NUM_CORES):
        row64 = row.to(tl.int64)
        keep = tl.load(commit_mask_ptr + row64 * MASK_STRIDE)
        if keep != 0:
            s = tl.load(write_loc_ptr + row64 * WRITE_STRIDE).to(tl.int64)
            r = tl.load(req_ptr + row64 * REQ_STRIDE).to(tl.int64)
            p = tl.load(pos_ptr + row64 * POS_STRIDE).to(tl.int64)
            d = r * CAPACITY + (p % CAPACITY)
            s_off = s * src_row_stride.to(tl.int64)
            d_off = d * dst_row_stride.to(tl.int64)
            for col_start in range(0, ROW_WIDTH, COL_BLOCK):
                cols = col_start + col_base
                mask = cols < ROW_WIDTH
                vals = tl.load(src_ptr + s_off + cols, mask=mask, other=0)
                tl.store(dst_ptr + d_off + cols, vals, mask=mask)
            tl.store(tags_ptr + d, p.to(tags_ptr.dtype.element_ty))


def _prepare_copy_views(src: torch.Tensor, dst: torch.Tensor):
    row_bytes = src.shape[-1] * src.element_size()
    use_i64 = row_bytes % 8 == 0 and src.data_ptr() % 8 == 0 and dst.data_ptr() % 8 == 0
    src_v = _flat_row_view(src, use_i64=use_i64)
    dst_v = _flat_row_view(dst, use_i64=use_i64)
    width = src_v.shape[1]
    max_block = 256 if use_i64 else 1024
    col_block = min(triton.next_power_of_2(max(width, 1)), max_block)
    return src_v, dst_v, width, col_block


def copy_request_window_rows(
    src: torch.Tensor,
    dst: torch.Tensor,
    src_loc: torch.Tensor,
    dst_loc: torch.Tensor,
) -> None:
    """Copy selected rows from src into dst using a single Triton-Ascend kernel."""
    num_rows = src_loc.numel()
    if num_rows == 0:
        return
    src_v, dst_v, width, col_block = _prepare_copy_views(src, dst)
    num_programs = max(1, min(num_rows, get_device_properties()[1]))
    _copy_request_window_rows_kernel[(num_programs,)](
        src_v,
        dst_v,
        src_loc,
        dst_loc,
        num_rows,
        src_v.stride(0),
        dst_v.stride(0),
        ROW_WIDTH=width,
        SRC_LOC_STRIDE=src_loc.stride(0),
        DST_LOC_STRIDE=dst_loc.stride(0),
        COL_BLOCK=col_block,
        NUM_CORES=num_programs,
    )


def commit_request_window_rows(
    src: torch.Tensor,
    dst: torch.Tensor,
    tags: torch.Tensor,
    write_loc: torch.Tensor,
    req: torch.Tensor,
    pos: torch.Tensor,
    commit_mask: torch.Tensor,
    *,
    capacity: int,
) -> None:
    """Copy kept workspace rows into per-request rings and update tags in one kernel."""
    num_rows = write_loc.numel()
    if num_rows == 0:
        return
    src_v, dst_v, width, col_block = _prepare_copy_views(src, dst)
    mask_u8 = (
        commit_mask.view(torch.uint8)
        if commit_mask.dtype == torch.bool
        else commit_mask
    )
    num_programs = max(1, min(num_rows, get_device_properties()[1]))
    _commit_request_window_rows_kernel[(num_programs,)](
        src_v,
        dst_v,
        tags,
        write_loc,
        req,
        pos,
        mask_u8,
        num_rows,
        src_v.stride(0),
        dst_v.stride(0),
        CAPACITY=capacity,
        ROW_WIDTH=width,
        WRITE_STRIDE=write_loc.stride(0),
        REQ_STRIDE=req.stride(0),
        POS_STRIDE=pos.stride(0),
        MASK_STRIDE=mask_u8.stride(0),
        COL_BLOCK=col_block,
        NUM_CORES=num_programs,
    )
