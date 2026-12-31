"""Fused multimax logit transform for Ascend NPUs."""

import torch
import triton
import triton.language as tl

from ..utils.triton_utils import get_device_properties


@triton.jit
def _relu(value):
    # Matches NPU F.relu/torch.relu: NaN stays NaN (comparison is false),
    # and both signed zeros map to +0.0 (<= is true for -0.0).
    return tl.where(value <= 0.0, 0.0, value)


@triton.jit
def _round_bf16(value, ROUND_BF16: tl.constexpr):
    # One Ascend vcast rounds to nearest even, matching the eager bf16 result.
    if ROUND_BF16:
        return value.to(tl.bfloat16).to(tl.float32)
    return value


@triton.jit
def _multimax_kernel(
    x_ptr,
    ranges_ptr,
    ts_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    ROUND_BF16: tl.constexpr,
):
    # Persistent grid: each program walks a contiguous range of tiles and
    # loads the eight scalar parameters once, amortizing per-program overhead.
    pid = tl.program_id(0).to(tl.int64)
    num_programs = tl.num_programs(0).to(tl.int64)
    total_tiles = tl.cdiv(n_elements, BLOCK_SIZE)
    tiles_per_program = tl.cdiv(total_tiles, num_programs)
    first_tile = pid * tiles_per_program
    end_tile = tl.minimum(first_tile + tiles_per_program, total_tiles)

    r0 = tl.load(ranges_ptr + 0).to(tl.float32)
    r1 = tl.load(ranges_ptr + 1).to(tl.float32)
    r2 = tl.load(ranges_ptr + 2).to(tl.float32)
    r3 = tl.load(ranges_ptr + 3).to(tl.float32)
    t0 = tl.load(ts_ptr + 0).to(tl.float32)
    t1 = tl.load(ts_ptr + 1).to(tl.float32)
    t2 = tl.load(ts_ptr + 2).to(tl.float32)
    t3 = tl.load(ts_ptr + 3).to(tl.float32)
    offsets = tl.arange(0, BLOCK_SIZE)

    for tile in tl.range(first_tile, end_tile):
        # Scalar int64 tile base keeps the flattened indexing correct past
        # 2**31 elements while per-tile element offsets and masks stay int32.
        block_start = tile * BLOCK_SIZE
        remaining = n_elements - block_start
        mask = offsets < tl.minimum(remaining, BLOCK_SIZE).to(tl.int32)

        x = tl.load(x_ptr + block_start + offsets, mask=mask, other=0.0).to(tl.float32)

        # Accumulate one branch at a time so only one branch vector is live at
        # a time, keeping peak FP32 vector register pressure low.
        branch = _round_bf16(_relu(r0 - x), ROUND_BF16)
        out = _round_bf16(x + _round_bf16(t0 * branch, ROUND_BF16), ROUND_BF16)
        branch = _round_bf16(_relu(x - r1), ROUND_BF16)
        out = _round_bf16(out + _round_bf16(t1 * branch, ROUND_BF16), ROUND_BF16)
        branch = _round_bf16(_relu(r2 - x), ROUND_BF16)
        square = _round_bf16(branch * branch, ROUND_BF16)
        out = _round_bf16(out + _round_bf16(t2 * square, ROUND_BF16), ROUND_BF16)
        branch = _round_bf16(_relu(x - r3), ROUND_BF16)
        square = _round_bf16(branch * branch, ROUND_BF16)
        out = out + _round_bf16(t3 * square, ROUND_BF16)

        # The store cast performs the final round-to-nearest-even; rounding
        # here first would add a redundant fp32->bf16->fp32->bf16 round trip.
        tl.store(
            out_ptr + block_start + offsets,
            out.to(out_ptr.dtype.element_ty),
            mask=mask,
        )


def multimax(x: torch.Tensor, ranges: torch.Tensor, ts: torch.Tensor) -> torch.Tensor:
    """Return the fused multimax transform of ``x``.

    Preconditions validated by ``operators.activation.multimax``: ``x`` is an
    NPU BF16/FP32 tensor, and ``ranges`` / ``ts`` are contiguous ``(4,)`` BF16
    tensors on ``x.device``.
    """
    x = x.contiguous()
    out = torch.empty_like(x)
    n_elements = x.numel()
    if n_elements == 0:
        return out
    # 2048-element tiles keep short/decode-sized launches light; prefill-sized
    # inputs use 4096-element tiles, which measured faster in the persistent
    # loop. Both stay within the vector-core memory for the live FP32 vectors.
    block = 2048 if n_elements <= 1 << 15 else 4096
    _, num_vectorcore = get_device_properties()
    num_programs = max(num_vectorcore, 1)
    grid = (min(triton.cdiv(n_elements, block), num_programs),)
    _multimax_kernel[grid](
        x,
        ranges,
        ts,
        out,
        n_elements,
        BLOCK_SIZE=block,
        ROUND_BF16=x.dtype == torch.bfloat16,
        enable_fp_fusion=x.dtype != torch.bfloat16,
    )
    return out
