# SPDX-License-Identifier: Apache-2.0
"""Vision operations for Ascend 910C and 950."""

from functools import lru_cache

import torch
import triton
import triton.language as tl
from triton.backends.ascend.compiler import NPUOptions

from ....operators.utils.generation import Generation, get_hardware

_FP32_EPS = tl.constexpr(torch.finfo(torch.float32).eps)
# A full QKV tile rotates two projections. On arch22, bound its working
# set to 4096 elements per projection. KV and narrower head shards keep
# eight rows. RMS scaling can amortize the channel weights over more rows.
_ARCH22 = get_hardware().generation == Generation.ARCH22
_VECTOR_ROWS = 8
_QKV_TILE_ELEMENTS = 4096
_SCALE_ROWS = 16 if _ARCH22 else _VECTOR_ROWS
_SILU_TILE = (32, 256)
# Image grids vary by request. Skip Triton's per-launch block
# batching selection for these already tiled kernels on versions offering it.
_LAUNCH_OPTIONS = (
    {"block_batching_factor": 1} if hasattr(NPUOptions, "block_batching_factor") else {}
)


# Pointer offsets can change when a rank projects remote KV rows. Disable
# pointer specialization so the same compiled kernel handles all offsets.
@lru_cache()
def _launcher(kernel, device, constants):
    """Cache only the compiled kernel, never tensors or a resolution-specific grid."""
    compiled = None

    def launch(grid, args):
        nonlocal compiled
        if compiled is None:
            compiled = kernel[grid](*args, *constants, **_LAUNCH_OPTIONS)
        else:
            compiled[grid](*args, *constants)

    return launch


def _launch(kernel, grid, args, *constants):
    # Dtypes are fixed by the operator contract. PARTS also selects whether
    # the second rotary output is a tensor or None.
    _launcher(kernel, args[0].device, constants)(grid, args)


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
):
    token = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    head = tl.arange(0, HEADS)
    col = tl.arange(0, DIM // 2)
    valid = token < tokens
    width: tl.constexpr = HEADS * DIM
    # Local rows have Q and K to rotate. Remote rows have only K.
    # Inputs interleave the projections per token. Outputs have one row
    # per token in each destination buffer.
    row = token[:, None, None] * width
    channel = head[None, :, None] * DIM + col[None, None, :]
    src = row * PARTS + channel
    dst = row + channel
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

    cols = tl.arange(0, width)
    data = tl.load(
        proj + (token[:, None] * PARTS + PARTS - 1) * width + cols[None, :],
        valid[:, None],
        other=0.0,
    )
    tl.store(value_out + token[:, None] * width + cols[None, :], data, valid[:, None])


def split_qkv_rope(projection, cos, sin, *, out):
    tokens, heads, dim = out[0].shape
    second = out[1] if len(out) == 3 else None
    rows = _VECTOR_ROWS
    if _ARCH22 and second is not None:
        rows = min(rows, _QKV_TILE_ELEMENTS // (heads * dim))
    _launch(
        _split_rotary_kernel,
        (triton.cdiv(tokens, rows), 1, 1),
        (projection, cos, sin, out[0], second, out[-1], tokens),
        len(out),
        heads,
        dim,
        cos.shape[1],
        rows,
    )
    return out


@triton.jit(do_not_specialize=["x", "out", "tokens"])
def _silu_mul_kernel(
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


def packed_silu_mul(x, *, out=None):
    tokens, width = x.shape
    width //= 2
    if out is None:
        out = x.new_empty(tokens, width)
    rows, cols = _SILU_TILE
    grid = (triton.cdiv(tokens, rows), triton.cdiv(width, cols), 1)
    _launch(_silu_mul_kernel, grid, (x, out, tokens), width, rows, cols)
    return out


@triton.jit
def _rms_scale(mean, eps):
    # CANN's Ascend 950 Rsqrt uses vector sqrt and high-precision division.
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
    return tl.where(root == float("inf"), 0.0, scale)


@triton.jit(do_not_specialize=["x", "weight", "means", "out", "tokens", "eps"])
def _scale_kernel(
    x, weight, means, out, tokens, eps, WIDTH: tl.constexpr, ROWS: tl.constexpr
):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, WIDTH)
    idx = row[:, None] * WIDTH + col[None, :]
    vals = tl.load(x + idx, row[:, None] < tokens, other=0.0).to(tl.float32)
    mean = tl.load(means + row, row < tokens, other=0.0)
    scale = _rms_scale(mean, eps)
    w = tl.load(weight + col)
    y = (vals * scale[:, None]) * w[None, :]
    tl.store(out + idx, y.to(tl.bfloat16), row[:, None] < tokens)


@triton.jit
def _add_residual(x, branch, residual, idx, valid):
    a = tl.load(x + idx, valid[:, None], other=0.0).to(tl.float32)
    b = tl.load(branch + idx, valid[:, None], other=0.0).to(tl.float32)
    # The residual is rounded before it enters the next RMSNorm.
    summed = (a + b).to(tl.bfloat16)
    tl.store(residual + idx, summed, valid[:, None])
    return summed.to(tl.float32)


@triton.jit(do_not_specialize=["x", "branch", "residual", "stats", "tokens"])
def _add_square_kernel(
    x,
    branch,
    residual,
    stats,
    tokens,
    WIDTH: tl.constexpr,
    ROWS: tl.constexpr,
):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, WIDTH)
    idx = row[:, None] * WIDTH + col[None, :]
    valid = row < tokens
    fp = _add_residual(x, branch, residual, idx, valid)
    tl.store(stats + idx, fp * fp, valid[:, None])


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
):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, WIDTH)
    idx = row[:, None] * WIDTH + col[None, :]
    valid = row < tokens
    fp = _add_residual(x, branch, residual, idx, valid)
    # On arch22 the row reduction matches the native FP32 mean. Keep
    # squares and scales on chip instead of spilling both between launches.
    mean = tl.sum(fp * fp, axis=1) * (1.0 / WIDTH)
    scale = _rms_scale(mean, eps)
    y = (fp * scale[:, None]) * tl.load(weight + col)[None, :]
    tl.store(out + idx, y.to(tl.bfloat16), valid[:, None])


def add_rmsnorm(x, branch, weight, eps, *, out):
    tokens, width = x.shape
    residual, normalized = out
    _launch(
        _add_rmsnorm_kernel,
        (triton.cdiv(tokens, _SCALE_ROWS), 1, 1),
        (x, branch, weight, residual, normalized, tokens, eps),
        width,
        _SCALE_ROWS,
    )
    return out


def add_residual_square(x, branch, *, out):
    tokens, width = x.shape
    residual, squares = out
    _launch(
        _add_square_kernel,
        (triton.cdiv(tokens, _VECTOR_ROWS), 1, 1),
        (x, branch, residual, squares, tokens),
        width,
        _VECTOR_ROWS,
    )
    return out


def rmsnorm_from_mean_square(x, mean_square, weight, eps, *, out):
    tokens, width = x.shape
    _launch(
        _scale_kernel,
        (triton.cdiv(tokens, _SCALE_ROWS), 1, 1),
        (x, weight, mean_square, out, tokens, eps),
        width,
        _SCALE_ROWS,
    )
    return out


# A tile copies at most 32 KiB of BF16 data. Cap rows separately so narrow
# head shards still distribute short sequences over multiple vector cores.
_TRANSPOSE_TILE_ELEMENTS = 16 * 1024
_MAX_TRANSPOSE_ROWS = 64


@triton.jit(do_not_specialize=["x", "out", "rows"])
def _transpose_groups_kernel(
    x,
    out,
    rows,
    GROUPS: tl.constexpr,
    WIDTH: tl.constexpr,
    TILE_ROWS: tl.constexpr,
    GROUPS_FIRST: tl.constexpr,
):
    group = tl.program_id(0)
    row = tl.program_id(1) * TILE_ROWS + tl.arange(0, TILE_ROWS)
    col = tl.arange(0, WIDTH)
    interleaved = (row[:, None] * GROUPS + group) * WIDTH + col[None, :]
    packed = (group * rows + row[:, None]) * WIDTH + col[None, :]
    valid = row[:, None] < rows
    if GROUPS_FIRST:
        values = tl.load(x + packed, valid, other=0.0)
        tl.store(out + interleaved, values, valid)
    else:
        values = tl.load(x + interleaved, valid, other=0.0)
        tl.store(out + packed, values, valid)


def transpose_vision_groups(x, *, out):
    # Tile the longer axis in both directions. Image rows stay dynamic while
    # the number of groups and the contiguous channel width specialize.
    first, second, width = x.shape
    groups_first = first < second
    groups, rows = (first, second) if groups_first else (second, first)
    tile_rows = min(_MAX_TRANSPOSE_ROWS, _TRANSPOSE_TILE_ELEMENTS // width)
    _launch(
        _transpose_groups_kernel,
        (groups, triton.cdiv(rows, tile_rows), 1),
        (x, out, rows),
        groups,
        width,
        tile_rows,
        groups_first,
    )
    return out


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
