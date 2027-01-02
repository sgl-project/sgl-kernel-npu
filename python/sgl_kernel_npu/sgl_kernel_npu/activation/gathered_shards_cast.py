from __future__ import annotations

import torch
import triton
import triton.language as tl
from sgl_kernel_npu.utils.triton_utils import get_device_properties

_BLOCK_SIZE = 16384


@triton.jit
def _gathered_shards_to_fp32_kernel(
    gathered_ptr,
    output_ptr,
    num_tokens,
    shard_width,
    vocab_size,
    output_row_stride,
    world_size: tl.constexpr,
    total_row_shards,
    NUM_PROGS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    task = pid
    while task < total_row_shards:
        row = task // world_size
        shard = task - row * world_size
        in_base = (shard * num_tokens + row) * shard_width
        out_base = row * output_row_stride + shard * shard_width
        valid_cols = tl.minimum(shard_width, vocab_size - shard * shard_width)
        offset = 0
        while offset < valid_cols:
            cols = offset + tl.arange(0, BLOCK_SIZE)
            mask = cols < valid_cols
            x = tl.load(gathered_ptr + in_base + cols, mask=mask).to(tl.float32)
            tl.store(output_ptr + out_base + cols, x, mask=mask)
            offset += BLOCK_SIZE
        task += NUM_PROGS


def gathered_shards_to_fp32(
    gathered: torch.Tensor,
    output: torch.Tensor,
) -> torch.Tensor:
    """Permute, crop, and cast rank-major gathered logits ``[world, tokens, shard]``
    into vocab-major FP32 ``output[rows, vocab]`` in a single contiguous AIV pass."""
    world, num_tokens, shard_width = gathered.shape
    num_rows, vocab_size = output.shape
    assert gathered.is_contiguous() and output.stride(1) == 1
    assert output.dtype == torch.float32
    assert num_rows <= num_tokens and vocab_size <= world * shard_width
    if num_rows == 0 or vocab_size == 0:
        return output

    _, num_vectorcore = get_device_properties()
    total_row_shards = num_rows * world
    num_progs = min(num_vectorcore, total_row_shards)
    _gathered_shards_to_fp32_kernel[(num_progs,)](
        gathered,
        output,
        num_tokens,
        shard_width,
        vocab_size,
        output.stride(0),
        world,
        total_row_shards,
        NUM_PROGS=num_progs,
        BLOCK_SIZE=_BLOCK_SIZE,
    )
    return output
