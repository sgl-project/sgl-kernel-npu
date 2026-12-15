import torch
import triton
import triton.language as tl

# An A3 sweep of 2 to 64 rows favored 16 as a balance for decode and prefill.
_ROWS_PER_PROGRAM = 16
# Keep wider inputs within the tested 16 x 64 tile footprint, or one full row.
_MAX_TILE_ELEMENTS = 1024


@triton.jit
def l1_norm_kernel(
    input_ptr,
    output_ptr,
    batch_size,
    hidden_size: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    first_row = tl.program_id(0) * BLOCK_ROWS
    block_size: tl.constexpr = BLOCK_ROWS * hidden_size
    offsets = first_row * hidden_size + tl.arange(0, block_size)
    mask = offsets < batch_size * hidden_size

    # Load consecutive rows at their actual width, including odd routing widths.
    values = tl.load(input_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    values = tl.reshape(values, (BLOCK_ROWS, hidden_size))
    rows = first_row + tl.arange(0, BLOCK_ROWS)
    # Only padded rows get a safe divisor. Real zero sums must retain NaN/Inf.
    sums = tl.where(rows < batch_size, tl.sum(values, axis=1), 1.0)
    result = values / sums[:, None]
    tl.store(output_ptr + offsets, tl.reshape(result, (block_size,)), mask=mask)


def l1_norm(input):
    batch_size, hidden_size = input.shape
    output = torch.empty(
        batch_size, hidden_size, device=input.device, dtype=torch.float32
    )
    if input.numel() == 0:
        return output

    block_rows = min(_ROWS_PER_PROGRAM, max(1, _MAX_TILE_ELEMENTS // hidden_size))
    grid = (triton.cdiv(batch_size, block_rows),)
    l1_norm_kernel[grid](input, output, batch_size, hidden_size, block_rows)
    return output
