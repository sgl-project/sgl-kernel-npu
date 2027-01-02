"""Independent PyTorch reference for gathered vocab-shard FP32 cast."""

import torch


def gathered_shards_to_fp32(
    gathered: torch.Tensor,
    output: torch.Tensor,
) -> torch.Tensor:
    """Permute, crop, and cast rank-major gathered logits using PyTorch ops."""
    world, _, shard_width = gathered.shape
    num_rows, vocab_size = output.shape
    if num_rows == 0 or vocab_size == 0:
        return output
    flat = (
        gathered[:, :num_rows]
        .permute(1, 0, 2)
        .reshape(num_rows, world * shard_width)[:, :vocab_size]
        .float()
    )
    return output.copy_(flat)
