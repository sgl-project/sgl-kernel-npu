"""Write only dead attention rows, including partial vector tiles."""

import torch
import triton
import triton.language as tl

from ..utils.triton_utils import get_device_properties


@triton.jit(do_not_specialize=["tokens"])
def _zero_invalid_attention_rows_kernel(
    output,
    row_status,
    tokens,
    MIN_VALID: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    SPLITS: tl.constexpr,
):
    program = tl.program_id(0)
    start = program % SPLITS * BLOCK
    for row in range(program // SPLITS, tokens, tl.num_programs(0) // SPLITS):
        value = tl.load(row_status + row).to(tl.int64)
        if value < MIN_VALID:
            base = output + row.to(tl.int64) * WIDTH
            for offset in range(start, WIDTH, BLOCK * SPLITS):
                columns = offset + tl.arange(0, BLOCK)
                tl.store(base + columns, 0.0, mask=columns < WIDTH)


def zero_invalid_attention_rows_(output, row_status, min_valid_slot):
    if output.device.type != "npu":
        raise ValueError("Triton attention row clearing requires an NPU")
    if not output.numel():
        return
    tokens, heads, dim = output.shape
    width = heads * dim
    block = min(4096, triton.next_power_of_2(width))
    with torch.npu.device(output.device):
        _, cores = get_device_properties()
        splits = min(triton.cdiv(width, block), max(1, cores // tokens))
        programs = min(tokens, cores) * splits
        _zero_invalid_attention_rows_kernel[(programs,)](
            output,
            row_status,
            tokens,
            MIN_VALID=1 if min_valid_slot is None else min_valid_slot,
            WIDTH=width,
            BLOCK=block,
            SPLITS=splits,
        )
