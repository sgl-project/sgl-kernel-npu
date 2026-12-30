# SPDX-License-Identifier: Apache-2.0

import triton
import triton.language as tl

from ..utils.cached_launch import _launch

# A tile copies at most 32 KiB of BF16 data. Cap rows separately so narrow
# head shards still distribute short sequences over multiple vector cores.
_TRANSPOSE_TILE_ELEMENTS = 16 * 1024
_MAX_TRANSPOSE_ROWS = 64


@triton.jit(do_not_specialize=["x", "out", "rows", "groups"])
def _transpose_groups_kernel(
    x,
    out,
    rows,
    groups,
    WIDTH: tl.constexpr,
    TILE_ROWS: tl.constexpr,
    GROUPS_FIRST: tl.constexpr,
):
    group = tl.program_id(0)
    row = tl.program_id(1) * TILE_ROWS + tl.arange(0, TILE_ROWS)
    col = tl.arange(0, WIDTH)
    interleaved = (row[:, None] * groups + group) * WIDTH + col[None, :]
    packed = (group * rows + row[:, None]) * WIDTH + col[None, :]
    valid = row[:, None] < rows
    if GROUPS_FIRST:
        values = tl.load(x + packed, valid, other=0.0)
        tl.store(out + interleaved, values, valid)
    else:
        values = tl.load(x + interleaved, valid, other=0.0)
        tl.store(out + packed, values, valid)


def transpose_groups(x, *, out):
    # Tile the longer axis in both directions. Both axis lengths stay dynamic.
    first, second, width = x.shape
    groups_first = first < second
    groups, rows = (first, second) if groups_first else (second, first)
    tile_rows = min(_MAX_TRANSPOSE_ROWS, _TRANSPOSE_TILE_ELEMENTS // width)
    _launch(
        _transpose_groups_kernel,
        (groups, triton.cdiv(rows, tile_rows), 1),
        (x, out, rows, groups),
        width,
        tile_rows,
        groups_first,
    )
    return out
