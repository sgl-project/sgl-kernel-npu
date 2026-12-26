# SPDX-License-Identifier: Apache-2.0
# Adapted from randgun/sglang@7984c82f6b, npu/dsv4/dsv41_dense_mqa.py
# and dsv41_paged_mqa_metadata.py.
"""Construct causal query lengths, request IDs and physical page rows."""

import torch
import triton
import triton.language as tl


@triton.jit
def query_owner_and_length(row, final_lens, cu_query_lens, num_requests):
    """Resolve a packed query row to its request and causal KV length."""
    request_tile: tl.constexpr = 32
    owner = 0
    for tile in range(tl.cdiv(num_requests, request_tile)):
        ids = tile * request_tile + tl.arange(0, request_tile)
        valid = ids < num_requests
        ends = tl.load(cu_query_lens + ids + 1, valid, 0)
        owner += tl.sum((valid & (row >= ends)).to(tl.int32), 0)
    # Empty requests have repeated boundaries. Graph padding uses the
    # sentinel request ID num_requests, distinct from every live request.
    live = owner < num_requests
    end = tl.load(cu_query_lens + owner + 1, live, 0)
    final = tl.load(final_lens + owner, live, 0).to(tl.int32)
    length = tl.where(live, tl.maximum(final - (end - row - 1), 0), 0)
    return owner, live, length


@triton.jit
def expand_index_page_row(
    pages, row_pages, row, owner, live, page_cols, page_stride, page_col_stride
):
    """Copy the request's physical pages into this query's contiguous row."""
    page_tile: tl.constexpr = 256
    for tile in range(tl.cdiv(page_cols, page_tile)):
        col = tile * page_tile + tl.arange(0, page_tile)
        page = tl.load(
            pages + owner * page_stride + col * page_col_stride,
            live & (col < page_cols),
            0,
        )
        tl.store(row_pages + row * page_cols + col, page, col < page_cols)


@triton.jit(
    do_not_specialize=["requests", "page_cols", "page_stride", "page_col_stride"]
)
def _prepare_dense_rows(
    final_lens,
    cu_query_lens,
    pages,
    row_lens,
    row_requests,
    row_pages,
    requests,
    page_cols,
    page_stride,
    page_col_stride,
    COMPRESS_RATIO: tl.constexpr,
):
    row = tl.program_id(0)
    owner, live, visible = query_owner_and_length(
        row, final_lens, cu_query_lens, requests
    )
    # Verify appends several queries from the same request. A row can only
    # see groups completed by its own position, including that position.
    tl.store(row_lens + row, visible // COMPRESS_RATIO)
    # Padding has its own request ID. DeepGEMM groups adjacent equal IDs
    # and takes the last row's length, so padding cannot share ID 0.
    tl.store(row_requests + row, owner)

    expand_index_page_row(
        pages, row_pages, row, owner, live, page_cols, page_stride, page_col_stride
    )


def prepare_paged_mqa_rows(
    final_lens: torch.Tensor,
    cu_query_lens: torch.Tensor,
    page_table: torch.Tensor,
    rows: int,
    compress_ratio: int,
):
    """Return per-query causal lengths and logical request-page mapping."""
    pages = page_table.shape[1]
    lengths = final_lens.new_empty((rows, 1), dtype=torch.int32)
    owners = final_lens.new_empty(rows, dtype=torch.int32)
    tables = final_lens.new_empty((rows, pages), dtype=torch.int32)
    if rows:
        _prepare_dense_rows[(rows,)](
            final_lens,
            cu_query_lens,
            page_table,
            lengths,
            owners,
            tables,
            final_lens.numel(),
            pages,
            page_table.stride(0),
            page_table.stride(1),
            compress_ratio,
            num_warps=1,
        )
    return lengths, owners, tables
