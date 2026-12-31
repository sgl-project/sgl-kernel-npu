# SPDX-License-Identifier: Apache-2.0

import triton
import triton.language as tl

from ..utils.cached_launch import _launch

# Tile both axes of the wider MLP projection. Each gate or up tile
# occupies 16 KiB in BF16, independent of the full projection width.
_SILU_TILE = (32, 256)


@triton.jit(do_not_specialize=["x", "out", "tokens"])
def _swiglu_kernel(
    x, out, tokens, WIDTH: tl.constexpr, ROWS: tl.constexpr, COLS: tl.constexpr
):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    col = tl.program_id(1) * COLS + tl.arange(0, COLS)
    valid = (row[:, None] < tokens) & (col[None, :] < WIDTH)
    src = row[:, None] * (2 * WIDTH) + col[None, :]
    gate = tl.load(x + src, valid, other=0.0).to(tl.float32)
    up = tl.load(x + src + WIDTH, valid, other=0.0).to(tl.float32)
    # F.silu produces a BF16 tensor before the multiplication.
    act = (gate / (1.0 + tl.exp(-gate))).to(tl.bfloat16)
    result = act.to(tl.float32) * up
    tl.store(out + row[:, None] * WIDTH + col[None, :], result.to(tl.bfloat16), valid)


def swiglu(x, *, out=None):
    tokens, width = x.shape
    width //= 2
    if out is None:
        out = x.new_empty(tokens, width)
    rows, cols = _SILU_TILE
    grid = (triton.cdiv(tokens, rows), triton.cdiv(width, cols), 1)
    _launch(_swiglu_kernel, grid, (x, out, tokens), width, rows, cols)
    return out
