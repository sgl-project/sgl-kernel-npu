# SPDX-License-Identifier: Apache-2.0

import triton
import triton.language as tl

from ...utils.device_utils import is_arch35
from ..utils.cached_launch import _VECTOR_ROWS, _launch

# Tile budget per projection for head-first output and arch22 QKV.
_QKV_TILE_ELEMENTS = 4096
_ARCH35 = is_arch35()


@triton.jit(
    do_not_specialize=[
        "proj",
        "cos",
        "sin",
        "first_out",
        "second_out",
        "value_out",
        "tokens",
    ]
)
def _split_rotary_kernel(
    proj,
    cos,
    sin,
    first_out,
    second_out,
    value_out,
    tokens,
    PARTS: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    ROWS: tl.constexpr,
    HEAD_FIRST: tl.constexpr,
):
    col = tl.arange(0, DIM // 2)
    width: tl.constexpr = HEADS * DIM
    if HEAD_FIRST:
        head = tl.program_id(0)
        token = tl.program_id(1) * ROWS + tl.arange(0, ROWS)
        src = (token[:, None, None] * PARTS * HEADS + head) * DIM + col[None, None, :]
        dst = (head * tokens + token[:, None, None]) * DIM + col[None, None, :]
    else:
        token = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        head = tl.arange(0, HEADS)
        row = token[:, None, None] * width
        channel = head[None, :, None] * DIM + col[None, None, :]
        src = row * PARTS + channel
        dst = row + channel
    valid = token < tokens
    table = token[:, None] * TABLE_WIDTH + col[None, :]
    c = tl.load(cos + table, valid[:, None], other=0.0)[:, None, :]
    s = tl.load(sin + table, valid[:, None], other=0.0)[:, None, :]
    for i in tl.static_range(PARTS - 1):
        out = first_out
        if i == 1:
            out = second_out
        base = proj + src + i * width
        first = tl.load(base, valid[:, None, None], other=0.0).to(tl.float32)
        second = tl.load(base + DIM // 2, valid[:, None, None], other=0.0).to(
            tl.float32
        )
        tl.store(
            out + dst, (first * c - second * s).to(tl.bfloat16), valid[:, None, None]
        )
        tl.store(
            out + dst + DIM // 2,
            (second * c + first * s).to(tl.bfloat16),
            valid[:, None, None],
        )

    if HEAD_FIRST:
        channel = tl.arange(0, DIM)
        cols = head * DIM + channel
        offset = (head * tokens + token[:, None]) * DIM + channel[None, :]
    else:
        cols = tl.arange(0, width)
        offset = token[:, None] * width + cols[None, :]
    data = tl.load(
        proj + (token[:, None] * PARTS + PARTS - 1) * width + cols[None, :],
        valid[:, None],
        other=0.0,
    )
    tl.store(value_out + offset, data, valid[:, None])


def split_qkv_rope(projection, cos, sin, *, out, head_first=False):
    second = out[1] if len(out) == 3 else None
    if head_first:
        # One program writes consecutive tokens of a single head.
        heads, tokens, dim = out[0].shape
        rows = _QKV_TILE_ELEMENTS // dim
        grid = (heads, triton.cdiv(tokens, rows), 1)
    else:
        tokens, heads, dim = out[0].shape
        rows = _VECTOR_ROWS
        if second is not None and not _ARCH35:
            rows = min(rows, _QKV_TILE_ELEMENTS // (heads * dim))
        grid = (triton.cdiv(tokens, rows), 1, 1)
    _launch(
        _split_rotary_kernel,
        grid,
        (projection, cos, sin, out[0], second, out[-1], tokens),
        len(out),
        heads,
        dim,
        cos.shape[1],
        rows,
        head_first,
    )
    return out
