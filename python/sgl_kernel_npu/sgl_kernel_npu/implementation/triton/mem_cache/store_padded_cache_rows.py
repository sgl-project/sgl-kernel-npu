"""BF16 scatter with one writer for the reserved padding slot."""

import torch
import triton
import triton.language as tl

from ..utils.triton_utils import get_device_properties


@triton.jit(do_not_specialize=["tokens", "capacity"])
def _store_padded_cache_rows_kernel(
    cache,
    slots,
    rows,
    paired_cache,
    tokens,
    capacity,
    row_stride,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    SLOT_TILE: tl.constexpr,
    PAIRED: tl.constexpr,
):
    program = tl.program_id(0)
    columns = tl.arange(0, BLOCK)
    if program == 0:
        for start in range(0, tokens, SLOT_TILE):
            indices = start + tl.arange(0, SLOT_TILE)
            batch = tl.load(slots + indices, mask=indices < tokens, other=1)
            if tl.max((batch <= 0).to(tl.int32), axis=0) != 0:
                tl.store(cache + columns, 0.0, mask=columns < WIDTH)
                if PAIRED:
                    tl.store(paired_cache + columns, 0.0, mask=columns < WIDTH)
                    tl.store(paired_cache + WIDTH + columns, 0.0, mask=columns < WIDTH)
    for row in range(program, tokens, tl.num_programs(0)):
        slot = tl.load(slots + row).to(tl.int64)
        if (slot > 0) & (slot < capacity):
            offsets = row.to(tl.int64) * row_stride + columns
            values = tl.load(rows + offsets, mask=columns < WIDTH, other=0.0)
            tl.store(cache + slot * WIDTH + columns, values, mask=columns < WIDTH)
            if PAIRED:
                first = 2 * slot * WIDTH + columns
                tl.store(paired_cache + first, values, mask=columns < WIDTH)
                tl.store(paired_cache + first + WIDTH, values, mask=columns < WIDTH)


def store_padded_cache_rows(cache, slots, rows, paired_cache=None):
    if cache.device.type != "npu":
        raise ValueError("Triton cache writes require an NPU")
    tokens = slots.numel()
    if not tokens:
        return
    capacity, width = cache.shape
    with torch.npu.device(cache.device):
        _, vector_cores = get_device_properties()
        _store_padded_cache_rows_kernel[(min(tokens, vector_cores),)](
            cache,
            slots,
            rows,
            paired_cache if paired_cache is not None else cache,
            tokens,
            capacity,
            rows.stride(0),
            WIDTH=width,
            BLOCK=triton.next_power_of_2(width),
            SLOT_TILE=256,
            PAIRED=paired_cache is not None,
        )
