"""Fused draft window construction for Ascend vector cores."""

import torch
import triton
import triton.language as tl

from ..utils.triton_utils import get_device_properties


@triton.jit(do_not_specialize=["rows"])
def _build_draft_window_kernel(
    seq_lens,
    valid_from,
    positions,
    lengths,
    rows,
    WINDOW: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HAS_LOWER_BOUND: tl.constexpr,
    WIDTH: tl.constexpr,
    TILE: tl.constexpr,
):
    columns = tl.arange(0, TILE)
    for row in range(tl.program_id(0), rows, tl.num_programs(0)):
        request = row // BLOCK_SIZE
        prefix = tl.load(seq_lens + request).to(tl.int32)
        visible = tl.minimum(prefix, WINDOW)
        if HAS_LOWER_BOUND:
            lower = tl.load(valid_from + request).to(tl.int32)
            visible = tl.minimum(visible, tl.maximum(prefix - lower, 0))
        length = visible + BLOCK_SIZE
        values = tl.where(columns < length, prefix - visible + columns, -1)
        tl.store(positions + row * WIDTH + columns, values, mask=columns < WIDTH)
        tl.store(lengths + row, tl.where(prefix > 0, length, 0))


def build_draft_window(seq_lens, window_size, block_size, *, valid_from=None):
    if seq_lens.device.type != "npu":
        raise ValueError("Triton draft windows require an NPU")
    rows = seq_lens.numel() * block_size
    width = triton.cdiv(window_size + block_size, 128) * 128
    if rows * width > 2**31 - 1:
        raise ValueError("draft positions exceed int32 addressing")
    positions = torch.empty((rows, width), dtype=torch.int32, device=seq_lens.device)
    lengths = torch.empty(rows, dtype=torch.int32, device=seq_lens.device)
    if rows:
        with torch.npu.device(seq_lens.device):
            _, vector_cores = get_device_properties()
            _build_draft_window_kernel[(min(rows, vector_cores),)](
                seq_lens,
                valid_from if valid_from is not None else seq_lens,
                positions,
                lengths,
                rows,
                WINDOW=window_size,
                BLOCK_SIZE=block_size,
                HAS_LOWER_BOUND=valid_from is not None,
                WIDTH=width,
                TILE=triton.next_power_of_2(width),
            )
    return positions, lengths
