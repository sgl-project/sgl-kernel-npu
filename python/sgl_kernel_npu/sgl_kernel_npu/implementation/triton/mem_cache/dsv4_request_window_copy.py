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
    src_loc_ptr,
    dst_loc_ptr,
    commit_tags_ptr,
    num_rows,
    src_row_stride,
    dst_row_stride,
    ROW_WIDTH: tl.constexpr,
    SRC_LOC_STRIDE: tl.constexpr,
    DST_LOC_STRIDE: tl.constexpr,
    TAG_STRIDE: tl.constexpr,
    COL_BLOCK: tl.constexpr,
    NUM_CORES: tl.constexpr,
):
    """Fused workspace-to-state row scatter and tag update over vector cores."""
    pid = tl.program_id(0)
    col_base = tl.arange(0, COL_BLOCK).to(tl.int64)

    for row in range(pid, num_rows, NUM_CORES):
        row64 = row.to(tl.int64)
        s = tl.load(src_loc_ptr + row64 * SRC_LOC_STRIDE).to(tl.int64)
        d = tl.load(dst_loc_ptr + row64 * DST_LOC_STRIDE).to(tl.int64)
        tag = tl.load(commit_tags_ptr + row64 * TAG_STRIDE)
        s_off = s * src_row_stride.to(tl.int64)
        d_off = d * dst_row_stride.to(tl.int64)
        for col_start in range(0, ROW_WIDTH, COL_BLOCK):
            cols = col_start + col_base
            mask = cols < ROW_WIDTH
            vals = tl.load(src_ptr + s_off + cols, mask=mask, other=0)
            tl.store(dst_ptr + d_off + cols, vals, mask=mask)
        tl.store(tags_ptr + d, tag)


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
    src_loc: torch.Tensor,
    dst_loc: torch.Tensor,
    commit_tags: torch.Tensor,
) -> None:
    """Copy workspace rows into state and update tags in a single Triton-Ascend kernel."""
    num_rows = src_loc.numel()
    if num_rows == 0:
        return
    src_v, dst_v, width, col_block = _prepare_copy_views(src, dst)
    if commit_tags.dtype != tags.dtype:
        commit_tags = commit_tags.to(tags.dtype)
    num_programs = max(1, min(num_rows, get_device_properties()[1]))
    _commit_request_window_rows_kernel[(num_programs,)](
        src_v,
        dst_v,
        tags,
        src_loc,
        dst_loc,
        commit_tags,
        num_rows,
        src_v.stride(0),
        dst_v.stride(0),
        ROW_WIDTH=width,
        SRC_LOC_STRIDE=src_loc.stride(0),
        DST_LOC_STRIDE=dst_loc.stride(0),
        TAG_STRIDE=commit_tags.stride(0),
        COL_BLOCK=col_block,
        NUM_CORES=num_programs,
    )
