# Copyright 2023-2026 SGLang Team
# SPDX-License-Identifier: Apache-2.0
"""Fused FP8 dequantization for Ascend Engram offload."""

import torch
import triton
import triton.language as tl

FP8_BLOCK_SIZE = 32


@triton.jit(do_not_specialize=["num_embed", "ids_c", "ids_s0", "ids_s1"])
def _engram_offload_dequant_kernel(
    staging_ptr,
    scale_ptr,
    ids_ptr,
    out_ptr,
    num_embed,
    ids_c,
    ids_s0,
    ids_s1,
    DIM: tl.constexpr,
    BLK: tl.constexpr,
    TILE: tl.constexpr,
):
    """Decode a tile of gathered codes using the logical ID's scale row."""
    pid = tl.program_id(0).to(tl.int64)
    row = pid // (DIM // TILE)
    offs = (pid % (DIM // TILE)) * TILE + tl.arange(0, TILE)
    vals = tl.load(
        staging_ptr.to(tl.pointer_type(tl.float8e4nv)) + row * DIM + offs
    ).to(tl.float32)
    idx = tl.load(ids_ptr + (row // ids_c) * ids_s0 + (row % ids_c) * ids_s1).to(
        tl.int64
    )
    safe = (idx >= 0) & (idx < num_embed)
    exps = tl.load(
        scale_ptr.to(tl.pointer_type(tl.uint8))
        + tl.where(safe, idx, 0) * (DIM // BLK)
        + offs // BLK
    ).to(tl.int32)
    # For e=0, multiply by 0.5 * 2**-126 to avoid a subnormal scale operand.
    scale = (tl.maximum(exps, 1) << 23).to(tl.float32, bitcast=True)
    vals = tl.where(exps == 0, vals * 0.5, vals)
    out = tl.where(safe, vals * scale, 0.0).to(tl.bfloat16)
    tl.store(out_ptr + row * DIM + offs, out)


def engram_offload_dequant(
    staging: torch.Tensor,
    scale: torch.Tensor,
    ids: torch.Tensor,
    out: torch.Tensor,
    *,
    num_embed: int,
) -> None:
    """Dequantize ``staging`` (uint8 [num_ids * DIM], one gathered code row
    per id) with ``scale`` (uint8 [num_embed, DIM // BLK] e8m0 rows) into ``out``
    (bf16 [T, C, DIM])."""
    num_rows = ids.numel()
    if num_rows == 0:
        return
    dim = out.shape[-1]
    # Both widths are powers of two, so each tile covers whole scale groups.
    tile = min(dim, 512)
    _engram_offload_dequant_kernel[(num_rows * (dim // tile),)](
        staging,
        scale,
        ids,
        out,
        num_embed,
        ids.shape[-1],
        ids.stride(0),
        ids.stride(-1),
        DIM=dim,
        BLK=FP8_BLOCK_SIZE,
        TILE=tile,
        num_warps=4,
    )
