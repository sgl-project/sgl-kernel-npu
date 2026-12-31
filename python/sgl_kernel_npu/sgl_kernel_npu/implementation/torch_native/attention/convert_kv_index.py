# SPDX-License-Identifier: Apache-2.0
# Source: deepseek-ai/DeepInfer@70081482, tilelang_ops/flash_mla_utils.py,
# vendored via sglang's dsv4/flashmla_kv_ops.
"""PyTorch reference for converting logical KV indices to physical slots."""

import torch


def convert_kv_index_ref(
    topk_idxs: torch.Tensor,
    block_size: int,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
) -> torch.Tensor:
    """Return ``topk_idxs`` remapped to physical KV-cache slot indices.

    The input tensor is not modified; the returned int32 tensor matches the
    in-place result of :func:`convert_kv_index`.
    """
    if not topk_idxs.is_contiguous():
        raise ValueError("topk_idxs must be contiguous")
    if not context_lens.is_contiguous():
        raise ValueError("context_lens must be contiguous")
    if not block_tables.is_contiguous():
        raise ValueError("block_tables must be contiguous")
    if topk_idxs.ndim != 3:
        raise ValueError("topk_idxs must be 3D [bsz, seqlen_q, topk_tokens]")
    if context_lens.ndim != 2:
        raise ValueError("context_lens must be 2D [bsz, seqlen_q]")
    if block_tables.ndim != 2:
        raise ValueError("block_tables must be 2D [bsz, max_num_blocks]")
    if (
        topk_idxs.dtype != torch.int32
        or context_lens.dtype != torch.int32
        or block_tables.dtype != torch.int32
    ):
        raise ValueError("topk_idxs, context_lens and block_tables must be int32")
    if not (topk_idxs.device == context_lens.device == block_tables.device):
        raise ValueError("topk_idxs, context_lens and block_tables must share a device")
    if not isinstance(block_size, int) or block_size <= 0:
        raise ValueError("block_size must be a positive int")
    b, s, k = topk_idxs.shape
    _b, _n = block_tables.shape
    if b != _b:
        raise ValueError("topk_idxs and block_tables batch sizes must match")
    if context_lens.shape != (b, s):
        raise ValueError(
            f"context_lens must have shape ({b}, {s}), "
            f"got {tuple(context_lens.shape)}"
        )
    if k <= 0 or k & (k - 1) != 0 or k > 4096:
        raise ValueError("topk_tokens must be a power of two in (0, 4096]")

    valid = torch.arange(k, device=topk_idxs.device).view(1, 1, k) < (
        context_lens.unsqueeze(-1)
    )
    # Invalid entries (>= context_lens) may contain uninitialized garbage, so
    # mask them to a safe logical index before gathering from block_tables.
    safe_topk = torch.where(valid, topk_idxs, torch.zeros_like(topk_idxs))
    logical_block = torch.div(safe_topk, block_size, rounding_mode="floor")
    physical_block = block_tables.gather(
        1, logical_block.reshape(b, s * k).long()
    ).reshape_as(topk_idxs)
    physical_idx = physical_block * block_size + safe_topk % block_size
    return torch.where(valid, physical_idx, -1).to(torch.int32)


__all__ = ["convert_kv_index_ref"]
