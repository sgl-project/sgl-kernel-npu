# SPDX-License-Identifier: Apache-2.0
# Adapted from randgun/sglang@7984c82f6b, npu/dsv4/dsv41_c1_mqa.py.

import triton
import triton.language as tl


@triton.jit(do_not_specialize=["block_cols", "k", "row_stride"])
def _restore_logical_ids(
    ids, candidates, block_cols, k, row_stride, BLOCK: tl.constexpr, TILE: tl.constexpr
):
    row = tl.program_id(0)
    col = tl.arange(0, TILE)
    ptr = ids + row * row_stride + col
    compact = tl.load(ptr, col < k, -1)
    picked = (compact >= 0) & (compact < block_cols * BLOCK)
    block = tl.load(candidates + row * block_cols + compact // BLOCK, picked, -1)
    result = tl.where(
        (block >= 0) & (block != 2147483647), block * BLOCK + compact % BLOCK, -1
    )
    tl.store(ptr, result, col < k)


def restore_mqa_indices(indices, blocks, block_size):
    rows, k = indices.shape
    if rows and k:
        _restore_logical_ids[(rows,)](
            indices,
            blocks,
            blocks.shape[1],
            k,
            indices.stride(0),
            block_size,
            triton.next_power_of_2(k),
            num_warps=1,
        )
    return indices
