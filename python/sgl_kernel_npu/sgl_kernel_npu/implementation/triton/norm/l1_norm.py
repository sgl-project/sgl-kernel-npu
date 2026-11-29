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
    BLOCK_WIDTH: tl.constexpr,
    valid_rows_ptr=None,
):
    pid = tl.program_id(0)
    block_size = (batch_size - 1) // NUM_CORES + 1
    row_begin = pid * block_size
    row_end = tl.minimum((pid + 1) * block_size, batch_size)
    if valid_rows_ptr is not None:
        valid_rows = tl.load(valid_rows_ptr)
    cols = tl.arange(0, BLOCK_WIDTH)
    for row_idx in range(row_begin, row_end):
        buffered_values = tl.load(
            input_ptr + row_idx * hidden_size + cols, cols < hidden_size, other=0
        )
        buffered_values /= tl.sum(buffered_values)
        result = buffered_values.to(tl.float32)
        if valid_rows_ptr is not None:
            result = tl.where(row_idx < valid_rows, result, 0.0)
        tl.store(output_ptr + row_idx * hidden_size + cols, result, cols < hidden_size)


def l1_norm(input, valid_rows=None):
    if not input.is_contiguous():
        raise ValueError("Triton l1_norm requires a contiguous input")
    batch_size = input.shape[0]
    hidden_size = input.shape[1]
    output = torch.empty(
        batch_size, hidden_size, device=input.device, dtype=torch.float32
    )
    _, num_vectorcore = get_device_properties()
    l1_norm_kernel[(num_vectorcore,)](
        input,
        output,
        batch_size,
        hidden_size,
        num_vectorcore,
        triton.next_power_of_2(hidden_size),
        valid_rows,
    )
    return output
