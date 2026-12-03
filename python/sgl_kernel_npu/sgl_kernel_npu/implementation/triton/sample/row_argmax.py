"""Row-wise FP32 argmax for Triton-Ascend, one program per row.

The operator is memory bound: the logits block is read once, so the kernel is
shaped around Ascend DMA behaviour rather than around the reduction.

* A 32 KB tile reaches ~1.3 TB/s per chip where an 8 KB tile stalls at ~0.25
  TB/s, so a row is streamed in tiles of 8192 FP32 elements.
* Deriving the index inside a tile costs four extra full-length vector passes
  (scalar broadcast, compare, select, second reduce) and roughly triples the
  time, so a tile only reports its maximum and the winning tile is re-read to
  resolve the index -- one extra tile of traffic instead of repeated index work.
* The row scan and index pass share one kernel.
"""

import torch
import triton
import triton.language as tl
from sgl_kernel_npu.implementation.triton.utils.triton_utils import (
    get_device_properties,
)
from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware

# 8192 FP32 elements (= 32 KB input tile) fits arch35's 248 KB UB with
# auto-multi-buffer and arch22's 192 KB UB with multibuffer=False (auto
# multi-buffer slightly exceeds 192 KB on arch22 for FP32); 16384 16-bit
# elements (= 32 KB input tile, ~200 KB live UB) fits in arch35's 248 KB UB.
_TILE_FP32 = 8192
_TILE_16BIT_ARCH22 = 8192
_TILE_16BIT_ARCH35 = 16384


@triton.jit
def _maximum_with_nan(a, b):
    return tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)


@triton.jit(do_not_specialize=["ROWS"])
def _row_argmax_kernel(
    X,
    OUT,
    N: tl.constexpr,
    SX: tl.constexpr,
    ROWS,
    TILES: tl.constexpr,
    TILE: tl.constexpr,
):
    for row in range(tl.program_id(0), ROWS, tl.num_programs(0)):
        base = X + row.to(tl.int64) * SX
        best = float("-inf")
        best_start = 0
        for tile in range(TILES):
            start = tile * TILE
            off = start + tl.arange(0, TILE)
            v = tl.load(base + off, off < N, float("-inf")).to(tl.float32)
            cur = tl.reduce(v, 0, _maximum_with_nan)
            # NaN is maximal, matching torch.argmax, and only the first is taken;
            # Explicit propagation avoids relying on backend-specific max defaults.
            take = (cur > best) | ((cur != cur) & (best == best))  # noqa: PLR0124
            best_start = tl.where(take, start, best_start)
            best = tl.where(take, cur, best)
        idx = best_start + tl.arange(0, TILE)
        w = tl.load(base + idx, idx < N, float("-inf")).to(tl.float32)
        sel = tl.where(best != best, w != w, w == best)  # noqa: PLR0124
        tl.store(OUT + row, tl.min(tl.where(sel, idx, N), 0).to(tl.int64))


def row_argmax(x: torch.Tensor) -> torch.Tensor:
    """FP32/BF16/FP16 row argmax with unit column stride; ties use the first index.

    Matches ``torch.argmax(dim=-1)`` for every row count, NaN included.
    """
    assert (
        x.ndim == 2
        and x.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and x.stride(1) == 1
    )
    rows, n = x.shape
    assert n > 0
    out = torch.empty(rows, dtype=torch.int64, device=x.device)
    if rows == 0:
        return out
    is_arch35 = get_hardware().generation == Generation.ARCH35
    if x.dtype == torch.float32:
        tile = _TILE_FP32
    elif is_arch35:
        tile = _TILE_16BIT_ARCH35
    else:
        tile = _TILE_16BIT_ARCH22
    _, num_vectorcore = get_device_properties()
    grid = (min(num_vectorcore, rows),)
    launch_kwargs = (
        {} if (is_arch35 or x.dtype != torch.float32) else {"multibuffer": False}
    )
    _row_argmax_kernel[grid](
        x,
        out,
        n,
        x.stride(0),
        rows,
        triton.cdiv(n, tile),
        TILE=tile,
        **launch_kwargs,
    )
    return out
