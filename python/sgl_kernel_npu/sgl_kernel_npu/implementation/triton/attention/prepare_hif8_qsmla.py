# SPDX-License-Identifier: Apache-2.0
"""Prepare the TND length inputs consumed by HiF8 QuantSparseFlashMlaMetadata."""

import triton
import triton.language as tl


@triton.jit(do_not_specialize=["batch", "width", "topk"])
def _prepare_hif8_qsmla(
    indices,
    query_ends,
    cu_q,
    used_q,
    lengths,
    empty_rows,
    batch,
    width,
    topk,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    # Physical offsets stay uniform even when the graph bucket is padded.
    if row < batch:
        end = tl.load(query_ends + row).to(tl.int32)
        prev_idx = tl.maximum(row - 1, 0)
        prev = tl.load(query_ends + prev_idx, mask=row > 0, other=0).to(tl.int32)
        tl.store(used_q + row, end - prev)
        tl.store(cu_q + row, row * width)
    if row == 0:
        tl.store(cu_q + batch, batch * width)

    # Count actual indices. Draft carry can refer to a previous step's TopK.
    live = tl.load(query_ends + (batch - 1)).to(tl.int32)
    cols = tl.arange(0, BLOCK)
    values = tl.load(indices + row * topk + cols, mask=cols < topk, other=-1)
    count = tl.sum((values >= 0).to(tl.int32), axis=0)
    count = tl.where(row < live, count, 0)
    tl.store(lengths + row, count)
    tl.store(empty_rows + row, count == 0)


def prepare_hif8_qsmla(indices, query_ends, cu_q, used_q, lengths, empty_rows):
    rows, _, topk = indices.shape
    batch = query_ends.numel()
    if not batch or not rows or rows % batch or not 0 < topk <= 4096:
        raise ValueError("Expected non-empty fixed-width HiF8 QSMLA input")
    if indices.shape[1] != 1 or cu_q.numel() != batch + 1 or used_q.numel() != batch:
        raise ValueError("Invalid HiF8 QSMLA buffer geometry")
    if lengths.numel() != rows or empty_rows.numel() != rows:
        raise ValueError("Invalid HiF8 QSMLA output size")
    tensors = (indices, query_ends, cu_q, used_q, lengths, empty_rows)
    if any(not x.is_contiguous() or x.device != indices.device for x in tensors):
        raise ValueError("Expected contiguous buffers on the same device")
    _prepare_hif8_qsmla[(rows,)](
        *tensors, batch, rows // batch, topk, triton.next_power_of_2(topk)
    )
