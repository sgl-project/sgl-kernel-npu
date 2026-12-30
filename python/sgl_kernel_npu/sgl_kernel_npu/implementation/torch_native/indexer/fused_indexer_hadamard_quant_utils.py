"""Shared PyTorch reference helpers for fused DSA Indexer Hadamard+INT8 kernels."""

from __future__ import annotations

import torch

__all__ = [
    "HEAD_DIM",
    "ROPE_DIM",
    "HALF_ROPE_DIM",
    "apply_partial_rope_bf16",
    "hadamard_quant_int8_bf16",
]

HEAD_DIM = 128
ROPE_DIM = 64
HALF_ROPE_DIM = 32


def apply_partial_rope_bf16(
    x: torch.Tensor,
    positions,
    cos_sin_cache,
    *,
    is_neox_style: bool,
) -> torch.Tensor:
    """Apply 64-dim partial RoPE in FP32 and round to BF16; keep trailing 64 nope."""
    if positions is None or cos_sin_cache is None:
        return x.clone(memory_format=torch.contiguous_format)

    cs = cos_sin_cache.index_select(0, positions.to(torch.long))
    cos = cs[:, :HALF_ROPE_DIM].to(torch.float32)
    sin = cs[:, HALF_ROPE_DIM:ROPE_DIM].to(torch.float32)
    if x.ndim == 3:
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)

    x_pe = x[..., :ROPE_DIM].to(torch.float32)
    x_nope = x[..., ROPE_DIM:]
    if is_neox_style:
        x1 = x_pe[..., :HALF_ROPE_DIM]
        x2 = x_pe[..., HALF_ROPE_DIM:ROPE_DIM]
        pe_out = torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1).to(
            torch.bfloat16
        )
    else:
        x1 = x_pe[..., 0::2]
        x2 = x_pe[..., 1::2]
        pe_out = (
            torch.stack((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)
            .flatten(-2)
            .to(torch.bfloat16)
        )
    return torch.cat((pe_out, x_nope), dim=-1).contiguous()


def hadamard_quant_int8_bf16(
    x_bf16: torch.Tensor,
    hadamard,
    *,
    apply_rope: bool,
    is_neox_style: bool,
    hadamard_is_prepared: bool,
    scale_dtype: torch.dtype,
):
    """Optional BF16 128-pt Hadamard matmul followed by per-row symmetric INT8 quant."""
    if hadamard is not None:
        h_bf16 = hadamard.to(torch.bfloat16)
        if hadamard_is_prepared and apply_rope and not is_neox_style:
            x_seg = torch.cat(
                (
                    x_bf16[..., 0:ROPE_DIM:2],
                    x_bf16[..., 1:ROPE_DIM:2],
                    x_bf16[..., ROPE_DIM:HEAD_DIM],
                ),
                dim=-1,
            )
            x_bf16 = x_seg @ h_bf16
        else:
            x_bf16 = x_bf16 @ h_bf16

    xf = x_bf16.to(torch.float32)
    absmax = xf.abs().amax(dim=-1)
    finfo = torch.finfo(scale_dtype)
    nonzero = absmax > 0.0
    safe_absmax = torch.where(nonzero, absmax, torch.ones_like(absmax))
    raw_scale = absmax / 127.0
    clamped_scale = raw_scale.clamp(min=finfo.tiny, max=finfo.max)
    in_range = (raw_scale >= finfo.tiny) & (raw_scale <= finfo.max)
    scale = torch.where(nonzero, clamped_scale, torch.ones_like(absmax))
    inv = torch.where(
        nonzero,
        torch.where(in_range, 127.0 / safe_absmax, 1.0 / clamped_scale),
        torch.zeros_like(absmax),
    ).unsqueeze(-1)
    scaled = xf * inv
    rounded = torch.where(
        scaled >= 0.0,
        torch.floor(scaled + 0.5),
        -torch.floor(-scaled + 0.5),
    )
    quant = rounded.clamp(-127.0, 127.0).to(torch.int8).contiguous()
    return quant, scale.to(scale_dtype).contiguous()
