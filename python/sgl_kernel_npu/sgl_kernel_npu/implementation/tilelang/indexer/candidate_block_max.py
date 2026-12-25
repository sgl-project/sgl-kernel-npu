# SPDX-License-Identifier: Apache-2.0
"""Block maximum for C1 dense scores.

The BF16 group reduction follows DeepInfer's Ascend candidate_blocks.py.
"""

import tilelang
import torch
from tilelang.ascend import language as T
from tilelang.ascend.language import simd as S

from ...utils.device_utils import get_npu_core_counts


@tilelang.jit(
    target="ascend",
    pass_configs={tilelang.PassConfigKey.TIR_DISABLE_VECTORIZE: True},
)
def _candidate_block_max(block_size: int, cores: int):
    rows = T.dynamic("rows")
    width = T.dynamic("width")
    logit_stride = T.dynamic("logit_stride")
    block_cols = T.dynamic("block_cols")
    score_stride = T.dynamic("score_stride")
    # A 16K tile loads 32 KiB of BF16 logits per pipeline stage.
    tokens_per_tile = 16384
    blocks_per_tile = tokens_per_tile // block_size
    tiles_per_row = T.ceildiv(width, tokens_per_tile)
    # Four stages overlap loads and stores. At block size 8 the UB buffers
    # use 4 * (32 KiB logits + 4 KiB scores) + 8 KiB FP32 maxima = 152 KiB.
    stages = 4

    @T.prim_func
    def reduce(
        logits: T.StridedTensor((rows, width), (logit_stride, 1), T.bfloat16),
        lengths: T.Tensor((rows,), T.int32),
        scores: T.StridedTensor((rows, block_cols), (score_stride, 1), T.bfloat16),
    ) -> None:
        with T.Kernel(cores) as core:
            logits_ub = T.alloc_shared((tokens_per_tile,), T.bfloat16)
            maxima_ub = T.alloc_shared((blocks_per_tile,), T.float32)
            scores_ub = T.alloc_shared((blocks_per_tile,), T.bfloat16)
            T.annotate_buffer_versions(
                {logits_ub: stages, maxima_ub: 1, scores_ub: stages}
            )
            for task in T.Persistent(
                [rows * tiles_per_row], cores, core, group_size=1, num_stages=stages
            ):
                row = task // tiles_per_row
                token_start = task % tiles_per_row * tokens_per_tile
                length = T.alloc_var(T.int32, lengths[row])
                if token_start < length:
                    block_start = token_start // block_size
                    token_count = T.min(tokens_per_tile, length - token_start)
                    blocks = T.ceildiv(token_count, block_size)
                    last = T.ceildiv(length, block_size) - block_start - 1
                    T.copy(
                        logits[row, token_start : token_start + token_count],
                        logits_ub[:token_count],
                    )
                    with T.SimdVF():
                        full = S.pset(32)
                        bf16_full = S.pset(16)
                        group_mask = S.pset(32, "PAT_VL8")
                        for group in T.serial(T.ceildiv(blocks, 8)):
                            if block_size == 16:
                                packed = S.vld(logits_ub[group * 128])
                                even = S.vcvt(packed, T.float32, bf16_full, part=0)
                                odd = S.vcvt(packed, T.float32, bf16_full, part=1)
                                values = S.vmax(even, odd, full)
                            else:
                                packed = S.vld(logits_ub[group * 64], dist="UNPK_B16")
                                values = S.vcvt(packed, T.float32, bf16_full)
                            maxima = S.vcgmax(values, full)
                            S.vsts(maxima_ub[group * 8], maxima, group_mask, extent=8)
                        S.mem_bar("VST_VLD")
                        for vector in T.serial(T.ceildiv(blocks, 64)):
                            first = vector * 64
                            maxima = S.vld(maxima_ub[first])
                            # TileLang 0.1.15 can lower the BF16 bound to +inf.
                            # Keep the largest finite BF16 value in FP32 for vmins.
                            finite = S.vmins(
                                maxima, T.float32(3.3895313892515355e38), full
                            )
                            # The newest block is always selectable. Its invalid
                            # suffix is immaterial even when this tile ends mid-block.
                            newest = S.vcmps(S.vci(first, T.int32), last, full, "eq")
                            forced = S.vdup(T.infinity(T.float32), T.float32, full)
                            result = S.vsel(forced, finite, newest)
                            S.vsts(
                                scores_ub[first],
                                S.vcvt(result, T.bfloat16, bf16_full),
                                full,
                                dist="PK_B32",
                            )
                    T.copy(
                        scores_ub[:blocks],
                        scores[row, block_start : block_start + blocks],
                    )

    return reduce


def candidate_block_max(logits, lengths, block_size):
    """Select over logical blocks. Storage padding is outside each row's end."""
    rows, width = logits.shape
    blocks = (width + block_size - 1) // block_size
    # DeepSelect TopK requires a row stride divisible by 1024 bytes.
    alignment = 1024 // logits.element_size()
    stride = (blocks + alignment - 1) // alignment * alignment
    scores = logits.new_empty((rows, stride))
    counts = torch.div(lengths + block_size - 1, block_size, rounding_mode="floor")
    if rows and width:
        _, cores = get_npu_core_counts(logits.device.index)
        _candidate_block_max(block_size, cores)(logits, lengths, scores[:, :blocks])
    return scores, counts
