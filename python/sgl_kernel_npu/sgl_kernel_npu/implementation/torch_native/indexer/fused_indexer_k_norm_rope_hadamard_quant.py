"""PyTorch reference for fused DSA Indexer K-path Norm + RoPE + Hadamard + INT8 quant."""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from .fused_indexer_hadamard_quant_utils import (
    HEAD_DIM,
    apply_partial_rope_bf16,
    hadamard_quant_int8_bf16,
)

__all__ = ["fused_indexer_k_norm_rope_hadamard_quant"]


def fused_indexer_k_norm_rope_hadamard_quant(
    k_proj: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_bias: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
    positions: Optional[torch.Tensor] = None,
    cos_sin_cache: Optional[torch.Tensor] = None,
    hadamard: Optional[torch.Tensor] = None,
    *,
    is_rms_norm: bool = True,
    is_neox_style: bool = True,
    do_quant: bool = True,
    dst_dtype: torch.dtype = torch.int8,
    scale_dtype: torch.dtype = torch.float32,
    hadamard_is_prepared: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Reference K-path RMSNorm/LayerNorm + Partial RoPE + Hadamard + Symmetric INT8 Quant."""
    del dst_dtype
    k2 = k_proj if k_proj.ndim == 2 else k_proj[:, 0, :]
    bs = k2.shape[0]
    if bs == 0:
        out_dtype = torch.int8 if do_quant else torch.bfloat16
        out = torch.empty((0, 1, HEAD_DIM), dtype=out_dtype, device=k_proj.device)
        scale = (
            torch.empty((0,), dtype=scale_dtype, device=k_proj.device)
            if do_quant
            else None
        )
        return out, scale

    kf = k2.to(torch.float32)
    wf = norm_weight.to(torch.float32)
    if is_rms_norm:
        rstd = torch.rsqrt(kf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
        normed = kf * rstd * wf.unsqueeze(0)
    else:
        mean = kf.mean(dim=-1, keepdim=True)
        diff = kf - mean
        var = diff.pow(2).mean(dim=-1, keepdim=True)
        normed = diff * torch.rsqrt(var + float(eps)) * wf.unsqueeze(0)
        if norm_bias is not None:
            normed = normed + norm_bias.to(torch.float32).unsqueeze(0)

    k_bf16 = normed.to(torch.bfloat16)
    apply_rope = positions is not None and cos_sin_cache is not None
    k_bf16 = apply_partial_rope_bf16(
        k_bf16, positions, cos_sin_cache, is_neox_style=is_neox_style
    )
    if not do_quant:
        return k_bf16.view(bs, 1, HEAD_DIM), None

    k_int8, scale = hadamard_quant_int8_bf16(
        k_bf16,
        hadamard,
        apply_rope=apply_rope,
        is_neox_style=is_neox_style,
        hadamard_is_prepared=hadamard_is_prepared,
        scale_dtype=scale_dtype,
    )
    return k_int8.view(bs, 1, HEAD_DIM), scale
