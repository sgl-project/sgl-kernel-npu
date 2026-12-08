"""NPU QSA expansion for complete blocks with prefix-valid Top-K output."""

from functools import lru_cache

import torch
import triton
import triton.language as tl

from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware

_INT32_MAX = 2**31 - 1
# A 2051-column output uses three tiles, with three entries in the last tile.
_OUTPUT_TILE = 1024
_MAX_GRID = 65535
# Native expansion is faster for large row counts; limit each chunk's elements.
_NATIVE_MIN_ROWS = 128
_NATIVE_CHUNK_ELEMENTS = 1 << 25


@lru_cache(maxsize=None)
def _vector_cores(device):
    return triton.runtime.driver.active.utils.get_device_properties(device)[
        "num_vectorcore"
    ]


@triton.jit(do_not_specialize=["ROWS", "BS0", "BS1", "PS", "LS"])
def _expand_prefix(
    blocks,
    positions,
    lengths,
    output,
    ROWS,
    BLOCK_TOPK: tl.constexpr,
    RATIO: tl.constexpr,
    WIDTH: tl.constexpr,
    BS0,
    BS1,
    PS,
    LS,
    TILE: tl.constexpr,
):
    TILES: tl.constexpr = triton.cdiv(WIDTH, TILE)
    bs0_64 = BS0.to(tl.int64)
    bs1_64 = BS1.to(tl.int64)
    ps_64 = PS.to(tl.int64)
    ls_64 = LS.to(tl.int64)
    # Independent output tiles share a bounded grid; task/row addresses stay int64.
    for task in range(
        tl.program_id(0).to(tl.int64), ROWS.to(tl.int64) * TILES, tl.num_programs(0)
    ):
        row = task // TILES
        col = (task % TILES).to(tl.int32) * TILE + tl.arange(0, TILE)
        ids = tl.arange(0, BLOCK_TOPK)
        selected = tl.load(blocks + row * bs0_64 + ids.to(tl.int64) * bs1_64).to(
            tl.int32
        )
        token_count = tl.sum((selected >= 0).to(tl.int32), 0) * RATIO
        visible = tl.load(positions + row * ps_64).to(tl.int32) + 1
        length = tl.load(lengths + row * ls_64).to(tl.int32)
        tail_start = visible // RATIO * RATIO
        tail_count = tl.minimum(
            visible - tail_start, tl.maximum(length - tail_start, 0)
        )
        # NPU gather accepts float payloads: bitcast, never round integer IDs.
        block = tl.gather(
            selected.to(tl.float32, bitcast=True),
            tl.minimum(col // RATIO, BLOCK_TOPK - 1),
            axis=0,
        ).to(tl.int32, bitcast=True)
        tail_offset = col - token_count
        value = tl.where(
            col < token_count,
            block * RATIO + col % RATIO,
            tl.where(
                (tail_offset >= 0) & (tail_offset < tail_count),
                tail_start + tail_offset,
                -1,
            ),
        )
        tl.store(output + row * WIDTH + col, value, mask=col < WIDTH)


def can_run_block_expansion(blocks, positions, lengths, ratio, topk):
    """Check host metadata only; device-value preconditions are listed below."""
    if type(ratio) is not int or type(topk) is not int:
        return False
    if ratio < 2 or topk <= 0 or topk % ratio or topk // ratio not in (512, 2048):
        return False
    # Leave room for padded tile columns; no overflow in int32 local arithmetic.
    width = topk + ratio - 1
    if width > _INT32_MAX - (_OUTPUT_TILE - 1):
        return False
    tensors = (blocks, positions, lengths)
    if not all(
        isinstance(t, torch.Tensor) and t.layout == torch.strided for t in tensors
    ):
        return False
    if blocks.ndim != 2 or blocks.shape[1] != topk // ratio:
        return False
    if positions.shape != lengths.shape or positions.shape != (blocks.shape[0],):
        return False
    if blocks.device.type != "npu":
        return False
    if not all(
        t.device == blocks.device and t.dtype in (torch.int32, torch.int64)
        for t in tensors
    ):
        return False
    if any(s < 0 for t in tensors for s in t.stride()):
        return False
    # Byte offsets and output allocation must remain representable in int64.
    limit = 2**63 - 1
    return blocks.shape[0] * width * 4 <= limit and all(
        (
            t.storage_offset()
            + sum(max(n - 1, 0) * s for n, s in zip(t.shape, t.stride()))
            + 1
        )
        * t.element_size()
        <= limit
        for t in tensors
    )


def expansion_branch(blocks, ratio, topk):
    """Metadata-only dispatch; see expand_blocks for shapes and preconditions."""
    rows = blocks.shape[0]
    return (
        "empty"
        if rows == 0
        else ("native_direct" if rows >= _NATIVE_MIN_ROWS else "direct_prefix")
    )


def _expand_native(blocks, positions, lengths, ratio, topk):
    rows = blocks.shape[0]
    output = torch.full(
        (rows, topk + ratio - 1), -1, dtype=torch.int32, device=blocks.device
    )
    offsets = torch.arange(ratio, dtype=torch.int32, device=blocks.device)
    values = blocks.int()[:, :, None]
    expanded = torch.where(values >= 0, values * ratio + offsets, -1)
    output[:, :topk].copy_(expanded.reshape(rows, topk))
    del values, expanded
    count = (blocks >= 0).sum(dim=1, dtype=torch.int32) * ratio
    visible = positions.int() + 1
    start = (
        (visible & (~(ratio - 1)))
        if (ratio & (ratio - 1)) == 0
        else torch.div(visible, ratio, rounding_mode="floor") * ratio
    )
    tail_offsets = torch.arange(ratio - 1, dtype=torch.int32, device=blocks.device)
    tail = start[:, None] + tail_offsets
    valid = (tail_offsets < (visible - start)[:, None]) & (
        tail < lengths.int()[:, None]
    )
    tail = torch.where(valid, tail, -1)
    # Each row writes distinct tail slots immediately after its full blocks.
    output.scatter_(1, (count[:, None] + tail_offsets).long(), tail)
    return output


def expand_blocks(blocks, positions, lengths, ratio, topk):
    """Expand selected blocks and append the current incomplete block's tail.

    blocks[R,K], positions[R] and lengths[R] are int32/int64 on one NPU;
    nonnegative strides and mixed integer dtypes are supported. K is 512
    or 2048, ratio>=2, and topk=K*ratio. Return int32 [R,topk+ratio-1].
    For ratio=4 and K=512, the output width is 2051, independent of TP.

    Callers must put complete, nonnegative block IDs first, followed only
    by -1 padding. Each selected block satisfies
    (b+1)*ratio <= min(position+1, length). Lengths fit int32 and active
    positions are below length; an empty row may use position=length=0.
    Preserve block order and duplicates, append the tail, then pad with -1.
    For example, block 10 expands to [40,41,42,43]; position=46,length=47
    appends [44,45,46]. Device contents are not scanned for validation.

    Below 128 rows, Triton writes 1024 output slots per tile. Larger inputs
    use native expansion in chunks of at most 2**25 output elements.
    Inputs are unchanged. Warm up before capture and keep metadata fixed;
    all three inputs may be updated in place before replay.
    """
    if not can_run_block_expansion(blocks, positions, lengths, ratio, topk):
        raise ValueError("Unsupported NPU model block expansion metadata")
    rows = blocks.shape[0]
    width = topk + ratio - 1
    # On Ascend 910B (arch22, Triton 3.2), tl.gather in _expand_prefix does not
    # lower reliably and 192 KB UB constrains tiling; _expand_native with bitwise
    # alignment runs cleanly on AI Vector Core with zero AI_CPU FloorDiv.
    if (
        expansion_branch(blocks, ratio, topk) == "native_direct"
        or get_hardware().generation == Generation.ARCH22
    ):
        chunk_rows = max(1, _NATIVE_CHUNK_ELEMENTS // width)
        if rows <= chunk_rows:
            return _expand_native(blocks, positions, lengths, ratio, topk)
        output = torch.empty((rows, width), dtype=torch.int32, device=blocks.device)
        for start in range(0, rows, chunk_rows):
            end = min(start + chunk_rows, rows)
            output[start:end].copy_(
                _expand_native(
                    blocks[start:end],
                    positions[start:end],
                    lengths[start:end],
                    ratio,
                    topk,
                )
            )
        return output
    output = torch.empty((rows, width), dtype=torch.int32, device=blocks.device)
    if rows:
        _expand_prefix[
            (
                min(
                    rows * triton.cdiv(width, _OUTPUT_TILE),
                    _MAX_GRID,
                    _vector_cores(blocks.device.index),
                ),
            )
        ](
            blocks,
            positions,
            lengths,
            output,
            rows,
            topk // ratio,
            ratio,
            width,
            *blocks.stride(),
            positions.stride(0),
            lengths.stride(0),
            _OUTPUT_TILE,
        )
    return output
