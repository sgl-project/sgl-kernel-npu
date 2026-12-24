# SPDX-License-Identifier: Apache-2.0
"""Fused Triton block-maximum reduction for C1 candidate selection on arch22."""

import torch
import triton
import triton.language as tl

from ...utils.device_utils import get_npu_core_counts

# 16K BF16 tokens = 32 KiB per tile, matching the TileLang arch35 tiling
# while staying comfortably within the 192 KiB Ascend 910B Unified Buffer.
_TOKENS_PER_TILE = 16384


@triton.jit
def _candidate_block_max_kernel(
    logits_ptr,
    lengths_ptr,
    scores_ptr,
    counts_ptr,
    logit_stride,
    score_stride,
    tiles_per_row,
    total_tasks,
    BLOCK_SIZE: tl.constexpr,
    BLOCKS_PER_TILE: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    TOKENS_PER_TILE: tl.constexpr = BLOCKS_PER_TILE * BLOCK_SIZE
    BF16_MAX: tl.constexpr = 3.3895313892515355e38

    offs_t = tl.arange(0, TOKENS_PER_TILE)
    offs_b = tl.arange(0, BLOCKS_PER_TILE)

    for task in range(pid, total_tasks, num_progs):
        row = task // tiles_per_row
        tile_idx = task % tiles_per_row
        length = tl.load(lengths_ptr + row)
        count = (length + BLOCK_SIZE - 1) // BLOCK_SIZE
        if tile_idx == 0:
            tl.store(counts_ptr + row, count)

        token_start = tile_idx * TOKENS_PER_TILE
        if token_start < length:
            block_start = tile_idx * BLOCKS_PER_TILE
            base_in = row * logit_stride + token_start
            rem = length - token_start
            if rem >= TOKENS_PER_TILE:
                vals_1d = tl.load(logits_ptr + base_in + offs_t)
                vals_2d = tl.reshape(vals_1d, (BLOCKS_PER_TILE, BLOCK_SIZE))
                maxima = tl.max(vals_2d, axis=1).to(tl.float32)
                finite = tl.minimum(maxima, BF16_MAX)
                block_ids = block_start + offs_b
                if block_start + BLOCKS_PER_TILE == count:
                    out = tl.where(
                        block_ids == count - 1, float("inf"), finite
                    ).to(tl.bfloat16)
                else:
                    out = finite.to(tl.bfloat16)
                tl.store(scores_ptr + row * score_stride + block_ids, out)
            else:
                vals_1d = tl.load(
                    logits_ptr + base_in + offs_t,
                    mask=offs_t < rem,
                    other=-float("inf"),
                )
                vals_2d = tl.reshape(vals_1d, (BLOCKS_PER_TILE, BLOCK_SIZE))
                maxima = tl.max(vals_2d, axis=1).to(tl.float32)
                finite = tl.minimum(maxima, BF16_MAX)
                block_ids = block_start + offs_b
                out = tl.where(
                    block_ids == count - 1, float("inf"), finite
                ).to(tl.bfloat16)
                tl.store(
                    scores_ptr + row * score_stride + block_ids,
                    out,
                    mask=block_ids < count,
                )


def candidate_block_max(logits, lengths, block_size):
    """Reduce visible BF16 logits into 1024-byte-aligned block scores on arch22."""
    rows, width = logits.shape
    blocks = (width + block_size - 1) // block_size
    # DeepSelect TopK requires a row stride divisible by 1024 bytes.
    alignment = 1024 // logits.element_size()
    stride = (blocks + alignment - 1) // alignment * alignment
    scores = logits.new_empty((rows, stride))
    if rows == 0 or width == 0:
        counts = torch.div(lengths + block_size - 1, block_size, rounding_mode="floor")
        return scores, counts

    counts = torch.empty((rows,), dtype=torch.int32, device=logits.device)
    blocks_per_tile = _TOKENS_PER_TILE // block_size
    tiles_per_row = (width + _TOKENS_PER_TILE - 1) // _TOKENS_PER_TILE
    total_tasks = rows * tiles_per_row
    _, cores = get_npu_core_counts(logits.device.index)
    grid = (min(total_tasks, cores),)
    _candidate_block_max_kernel[grid](
        logits,
        lengths,
        scores,
        counts,
        logits.stride(0),
        stride,
        tiles_per_row,
        total_tasks,
        BLOCK_SIZE=block_size,
        BLOCKS_PER_TILE=blocks_per_tile,
    )
    return scores, counts
