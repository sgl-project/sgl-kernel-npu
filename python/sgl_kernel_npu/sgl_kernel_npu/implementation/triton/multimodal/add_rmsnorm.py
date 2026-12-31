# SPDX-License-Identifier: Apache-2.0

import torch
import triton
import triton.language as tl

from ...utils.device_utils import is_arch35
from ..utils.cached_launch import _VECTOR_ROWS, _launch

_FP32_EPS = tl.constexpr(torch.finfo(torch.float32).eps)
_ARCH35 = is_arch35()
_SCALE_ROWS = _VECTOR_ROWS if _ARCH35 else 16
_FP32_LANES = 64


@triton.jit
def _apply_rmsnorm(values, mean, weight, eps):
    # On arch35, CANN implements Rsqrt with vector sqrt and high-precision division.
    # One Newton step recovers the rounding lost by a plain reciprocal.
    root = tl.sqrt(mean + eps)
    inv = 1.0 / root
    error = tl.fma(-root, inv, tl.full(mean.shape, 1.0, tl.float32))
    # A positive half-ulp correction at a power of two rounds down, but
    # the remaining reciprocal series puts the exact value above the tie.
    half_eps: tl.constexpr = 0.5 * _FP32_EPS
    error = tl.where(error == half_eps, half_eps * (1.0 + _FP32_EPS), error)
    scale = tl.fma(inv, error, inv)
    # A finite BF16 residual can overflow when squared in FP32.
    scale = tl.where(root == float("inf"), 0.0, scale)
    return ((values * scale[:, None]) * weight[None, :]).to(tl.bfloat16)


@triton.jit(
    do_not_specialize=["x", "branch", "weight", "residual", "out", "tokens", "eps"]
)
def _add_rmsnorm_kernel(
    x,
    branch,
    weight,
    residual,
    out,
    tokens,
    eps,
    WIDTH: tl.constexpr,
    ROWS: tl.constexpr,
    FOLDS: tl.constexpr,
):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, WIDTH)
    idx = row[:, None] * WIDTH + col[None, :]
    valid = row < tokens
    a = tl.load(x + idx, valid[:, None], other=0.0).to(tl.float32)
    b = tl.load(branch + idx, valid[:, None], other=0.0).to(tl.float32)
    # The next block consumes the same rounded sum that we normalize.
    summed = (a + b).to(tl.bfloat16)
    tl.store(residual + idx, summed, valid[:, None])
    fp = summed.to(tl.float32)
    # Fold wide rows to one FP32 vector on arch35. This keeps the reduction
    # independent of image length and close to the native short-grid result.
    squares = fp * fp
    for step in tl.static_range(FOLDS):
        halves = tl.reshape(squares, (ROWS, 2, WIDTH >> (step + 1)))
        # Nonnegative squares allow abs to keep adjacent folds separate.
        squares = tl.abs(tl.sum(halves, axis=1))
    mean = tl.sum(squares, axis=1) * (1.0 / WIDTH)
    y = _apply_rmsnorm(fp, mean, tl.load(weight + col), eps)
    tl.store(out + idx, y, valid[:, None])


def add_rmsnorm(x, branch, weight, eps, *, out):
    tokens, width = x.shape
    residual, normalized = out
    folds = max(0, width.bit_length() - _FP32_LANES.bit_length()) if _ARCH35 else 0
    _launch(
        _add_rmsnorm_kernel,
        (triton.cdiv(tokens, _SCALE_ROWS), 1, 1),
        (x, branch, weight, residual, normalized, tokens, eps),
        width,
        _SCALE_ROWS,
        folds,
    )
    return out
