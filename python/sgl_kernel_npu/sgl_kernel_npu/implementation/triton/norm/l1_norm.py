import torch
import triton
import triton.language as tl
from sgl_kernel_npu.implementation.triton.utils.triton_utils import (
    get_device_properties,
)


@triton.jit
def l1_norm_kernel(
    input_ptr,
    output_ptr,
    batch_size,
    hidden_size: tl.constexpr,
    NUM_CORES: tl.constexpr,
):
    pid = tl.program_id(0)
    block_size = (batch_size - 1) // NUM_CORES + 1
    row_begin = pid * block_size
    row_end = tl.minimum((pid + 1) * block_size, batch_size)
    for row_idx in range(row_begin, row_end):
        cols = tl.arange(0, hidden_size)
        buffered_values = tl.load(input_ptr + row_idx * hidden_size + cols)
        buffered_values /= tl.sum(buffered_values)
        tl.store(
            output_ptr + row_idx * hidden_size + cols, buffered_values.to(tl.float32)
        )


@triton.jit
def _l1_norm_rows_kernel(
    input_ptr,
    output_ptr,
    batch_size,
    hidden_size: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    cols = tl.arange(0, hidden_size)
    offsets = rows[:, None] * hidden_size + cols[None, :]
    valid = rows < batch_size
    values = tl.load(input_ptr + offsets, mask=valid[:, None], other=0.0).to(tl.float32)
    # Only padded rows get a safe divisor. Real zero sums must retain NaN/Inf.
    sums = tl.where(valid, tl.sum(values, axis=1), 1.0)
    tl.store(output_ptr + offsets, values / sums[:, None], mask=valid[:, None])


def l1_norm(input):
    batch_size = input.shape[0]
    hidden_size = input.shape[1]
    output = torch.empty(
        batch_size, hidden_size, device=input.device, dtype=torch.float32
    )
    if batch_size == 0:
        return output

    # Batch common routing widths. Narrow rows (e.g. top-4) can regress with tiling.
    if hidden_size in (8, 16, 32):
        block_rows = 32
        _l1_norm_rows_kernel[(triton.cdiv(batch_size, block_rows),)](
            input, output, batch_size, hidden_size, block_rows
        )
        return output

    _, num_vectorcore = get_device_properties()
    l1_norm_kernel[(num_vectorcore,)](
        input, output, batch_size, hidden_size, num_vectorcore
    )
    return output
