"""Fused same-shape sigmoid gating on Ascend vector cores."""

import torch
import triton
import triton.language as tl

from ..utils.triton_utils import get_device_properties

_ELEM_BLOCK_SIZE = 2048
# 4096 FP32 elements (16 KiB per vector) keeps x, gate, sigmoid, and output
# comfortably inside A3 192 KiB UB while amortizing 2D row-stride setup across
# wider ERNIE 5.5 Flash attention gate slices (8192 / 16384 columns).
_STRIDED_BLOCK_SIZE = 4096


@triton.jit
def _fused_sigmoid_mul_kernel(
    x_ptr,
    gate_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    ROUND_SIGMOID: tl.constexpr = False,
):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    block_start = pid * BLOCK_SIZE

    for offset in tl.range(block_start, n_elements, num_programs * BLOCK_SIZE):
        idx = offset + tl.arange(0, BLOCK_SIZE)
        mask = idx < n_elements
        x = tl.load(x_ptr + idx, mask=mask).to(tl.float32)
        g = tl.load(gate_ptr + idx, mask=mask).to(tl.float32)
        sig = tl.sigmoid(g)
        if ROUND_SIGMOID:
            sig = sig.to(gate_ptr.dtype.element_ty).to(tl.float32)
        out = x * sig
        tl.store(out_ptr + idx, out.to(x_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _fused_sigmoid_mul_2d_kernel(
    x_ptr,
    gate_ptr,
    out_ptr,
    rows,
    cols,
    col_tiles,
    x_row_stride,
    gate_row_stride,
    BLOCK_SIZE: tl.constexpr,
    ROUND_SIGMOID: tl.constexpr = False,
):
    """Row-contiguous 2D inputs, including rows strided across a wider buffer."""
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    total_tiles = rows * col_tiles
    tiles_per_program = tl.cdiv(total_tiles, num_programs)
    start = pid * tiles_per_program
    end = tl.minimum(start + tiles_per_program, total_tiles)
    for tile in tl.range(start, end):
        row = tile // col_tiles
        col_tile = tile - row * col_tiles
        col = col_tile * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = col < cols
        row64 = row.to(tl.int64)
        x = tl.load(x_ptr + row64 * x_row_stride + col, mask=mask, other=0.0).to(
            tl.float32
        )
        g = tl.load(gate_ptr + row64 * gate_row_stride + col, mask=mask, other=0.0).to(
            tl.float32
        )
        sig = tl.sigmoid(g)
        if ROUND_SIGMOID:
            sig = sig.to(gate_ptr.dtype.element_ty).to(tl.float32)
        out = x * sig
        tl.store(
            out_ptr + row64 * cols + col,
            out.to(x_ptr.dtype.element_ty),
            mask=mask,
        )


def fused_sigmoid_mul(
    x: torch.Tensor, gate: torch.Tensor, *, round_sigmoid: bool = False
) -> torch.Tensor:
    """Apply sigmoid gating, reading strided row slices directly.

    Contiguous inputs use the persistent element-wise kernel with the legacy
    2048-element tiling. Row-contiguous 2D views such as tail-column slices of
    a wider buffer use a persistent strided 2D kernel without making full
    copies. When ``round_sigmoid`` is true, the FP32 sigmoid is rounded to the
    gate dtype before the FP32 multiply.
    """
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    n = out.numel()
    if n == 0:
        return out

    _, num_vectorcore = get_device_properties()
    num_programs = max(num_vectorcore, 1)
    # Rounding an FP32 sigmoid to FP32 is a no-op; avoid compiling a duplicate variant.
    effective_round_sigmoid = round_sigmoid and gate.dtype != torch.float32

    use_2d = (
        x.dim() == 2
        and x.shape == gate.shape
        and x.stride(1) == 1
        and gate.stride(1) == 1
        and (not x.is_contiguous() or not gate.is_contiguous())
    )
    if use_2d:
        rows, cols = x.shape
        col_tiles = triton.cdiv(cols, _STRIDED_BLOCK_SIZE)
        total_tiles = rows * col_tiles
        grid = (min(total_tiles, num_programs),)
        _fused_sigmoid_mul_2d_kernel[grid](
            x,
            gate,
            out,
            rows,
            cols,
            col_tiles,
            x.stride(0),
            gate.stride(0),
            BLOCK_SIZE=_STRIDED_BLOCK_SIZE,
            ROUND_SIGMOID=effective_round_sigmoid,
        )
        return out

    x = x.contiguous()
    gate = gate.contiguous()
    num_blocks = min(triton.cdiv(n, _ELEM_BLOCK_SIZE), num_programs)
    _fused_sigmoid_mul_kernel[(num_blocks,)](
        x,
        gate,
        out,
        n,
        BLOCK_SIZE=_ELEM_BLOCK_SIZE,
        ROUND_SIGMOID=effective_round_sigmoid,
    )
    return out
