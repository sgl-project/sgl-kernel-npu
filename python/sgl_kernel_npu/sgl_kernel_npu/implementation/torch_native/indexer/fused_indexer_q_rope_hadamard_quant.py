"""PyTorch reference for fused DSA Indexer Q-path RoPE + Hadamard + INT8 quant."""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from .fused_indexer_hadamard_quant_utils import (
    HEAD_DIM,
    apply_partial_rope_bf16,
    hadamard_quant_int8_bf16,
)

__all__ = ["fused_indexer_q_rope_hadamard_quant"]


def fused_indexer_q_rope_hadamard_quant(
    q: torch.Tensor,
    positions: Optional[torch.Tensor] = None,
    cos_sin_cache: Optional[torch.Tensor] = None,
    hadamard: Optional[torch.Tensor] = None,
    *,
    is_neox_style: bool = True,
    do_quant: bool = True,
    dst_dtype: torch.dtype = torch.int8,
    scale_dtype: torch.dtype = torch.float16,
    hadamard_is_prepared: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Reference Q-path Partial RoPE + Hadamard + Symmetric INT8 Dynamic Quant."""
    del dst_dtype
    bs, n_heads, _ = q.shape
    if bs * n_heads == 0:
        out_dtype = torch.int8 if do_quant else torch.bfloat16
        out = torch.empty((bs, n_heads, HEAD_DIM), dtype=out_dtype, device=q.device)
        scale = (
            torch.empty((bs, n_heads), dtype=scale_dtype, device=q.device)
            if do_quant
            else None
        )
        return out, scale

    apply_rope = positions is not None and cos_sin_cache is not None
    q_bf16 = apply_partial_rope_bf16(
        q, positions, cos_sin_cache, is_neox_style=is_neox_style
    )
    if not do_quant:
        return q_bf16, None

    return hadamard_quant_int8_bf16(
        q_bf16,
        hadamard,
        apply_rope=apply_rope,
        is_neox_style=is_neox_style,
        hadamard_is_prepared=hadamard_is_prepared,
        scale_dtype=scale_dtype,
    )
