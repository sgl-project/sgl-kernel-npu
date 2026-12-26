# SPDX-License-Identifier: Apache-2.0
# Adapted from randgun/sglang@7984c82f6b, npu/dsv4/dsv41_c1_mqa.py.

import triton
import triton.language as tl


@triton.jit
def _selected_token_count(count, last_block, length, BLOCK: tl.constexpr):
    newest = (count > 0) & (last_block == (length - 1) // BLOCK)
    missing = (BLOCK - length % BLOCK) % BLOCK
    return count * BLOCK - tl.where(newest, missing, 0)


@triton.jit(
    do_not_specialize=["block_cols", "row_stride", "col_stride", "count_stride"]
)
def _prepare_ordered_c1_blocks(
    candidates,
    counts,
    causal_lens,
    padded_candidates,
    compact_lens,
    block_cols,
    row_stride,
    col_stride,
    count_stride,
    BLOCK: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, TILE)
    count = tl.maximum(0, tl.minimum(tl.load(counts + row * count_stride), block_cols))
    src = candidates + row * row_stride
    active = (cols < block_cols) & (cols < count)
    blocks = tl.load(src + cols * col_stride, active, 2147483647)
    tl.store(padded_candidates + row * block_cols + cols, blocks, cols < block_cols)
    # DeepSelect already orders the valid prefix by logical block index.
    last = tl.load(src + (count - 1) * col_stride, count > 0, -1)
    length = tl.load(causal_lens + row)
    tl.store(compact_lens + row, _selected_token_count(count, last, length, BLOCK))


def prepare_mqa_candidate_blocks(candidates, counts, lengths, block_size):
    rows, cols = candidates.shape
    blocks = candidates.new_empty((rows, cols))
    compact_lens = counts.new_empty(rows)
    if rows:
        _prepare_ordered_c1_blocks[(rows,)](
            candidates,
            counts,
            lengths,
            blocks,
            compact_lens,
            cols,
            candidates.stride(0),
            candidates.stride(1),
            counts.stride(0),
            block_size,
            triton.next_power_of_2(cols),
            num_warps=1,
        )
    return blocks, compact_lens
