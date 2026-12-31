# SPDX-License-Identifier: Apache-2.0

import triton
import triton.language as tl

from ..utils.cached_launch import _launch

# One program filters a contiguous row segment. At 2,048 columns a single
# int32 accumulator occupies 8 KiB, leaving room for loads and conversions.
_FILTER_COLUMNS = 2048


@triton.jit(
    do_not_specialize=[
        "x",
        "indices",
        "weights",
        "out",
        "height",
        "width",
        "rows",
        "taps",
    ]
)
def _resample_rows_kernel(
    x,
    indices,
    weights,
    out,
    height,
    width,
    rows,
    taps,
    BITS: tl.constexpr,
    COLUMNS: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.program_id(1) * COLUMNS + tl.arange(0, COLUMNS)
    valid = cols < width
    acc = tl.full((COLUMNS,), 1 << (BITS - 1), tl.int32)
    # Load each source index and coefficient once for the entire segment.
    for tap in range(taps):
        offset = tap * rows + row
        source = tl.minimum(tl.maximum(tl.load(indices + offset), 0), height - 1)
        weight = tl.load(weights + offset)
        pixels = tl.load(x + source * width + cols, valid, other=0)
        acc = acc + pixels.to(tl.int32) * weight
    result = tl.minimum(tl.maximum(acc >> BITS, 0), 255)
    tl.store(out + row * width + cols, result.to(tl.uint8), valid)


def resample_rows_u8(x, indices, weights, *, precision_bits):
    taps, rows = indices.shape
    height, width = x.shape
    out = x.new_empty(rows, width)
    grid = (rows, triton.cdiv(width, _FILTER_COLUMNS), 1)
    _launch(
        _resample_rows_kernel,
        grid,
        (x, indices, weights, out, height, width, rows, taps),
        precision_bits,
        _FILTER_COLUMNS,
    )
    return out
