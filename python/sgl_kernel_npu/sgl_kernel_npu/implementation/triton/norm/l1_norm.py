import torch
import triton
import triton.language as tl

# Eight rows avoided narrow-row regressions in the A3 sweep.
_ROWS_PER_PROGRAM = 8
# Bound the tile for wider inputs while keeping each row intact.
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
    rows = first_row + tl.arange(0, BLOCK_ROWS)
    cols = tl.arange(0, hidden_size)
    valid = rows < batch_size
    offsets = rows[:, None] * hidden_size + cols[None, :]
    values = tl.load(input_ptr + offsets, mask=valid[:, None], other=0.0).to(tl.float32)
    # Only missing rows get a safe divisor. Preserve real zero sums.
    sums = tl.where(valid, tl.sum(values, axis=1), 1.0)
    result = values / sums[:, None]

    block_size: tl.constexpr = BLOCK_ROWS * hidden_size
    out = first_row * hidden_size + tl.arange(0, block_size)
    tl.store(
        output_ptr + out,
        tl.reshape(result, (block_size,)),
        mask=out < batch_size * hidden_size,
    )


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
