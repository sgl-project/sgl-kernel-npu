"""Shared Triton helpers and constants for DSA Lightning Indexer preprocessing."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# Architectural dimensions of the DSA Lightning Indexer head:
# 128 total features per head = 64 rotary features + 64 pass-through (nope) features.
HEAD_DIM = 128
ROPE_DIM = 64

# 16 rows per program matches Ascend Cube 16x16 fractal tile alignment for 2-D
# tl.dot Hadamard transforms and emits 32-byte aligned 16-element FP16 scales.
BLOCK_M = 16

# Symmetric INT8 quantization dynamic range [-127, 127] matching CANN dynamic_quant.
INT8_QMAX = 127.0


def prepare_interleaved_hadamard_128(hadamard: torch.Tensor) -> torch.Tensor:
    """Permute [128, 128] Hadamard rows to `[even_rope(32), odd_rope(32), nope(64)]`.

    Pre-permuting rows lets interleaved-RoPE kernel tiles issue three contiguous
    2-D block loads instead of per-tile strided 2-D gathers.
    """
    h_bf16 = hadamard.to(torch.bfloat16)
    return torch.cat(
        (h_bf16[0:ROPE_DIM:2], h_bf16[1:ROPE_DIM:2], h_bf16[ROPE_DIM:HEAD_DIM]),
        dim=0,
    ).contiguous()


def normalize_hadamard_arg(
    hadamard: torch.Tensor,
    *,
    is_neox_style: bool,
    apply_rope: bool,
    hadamard_is_prepared: bool,
) -> torch.Tensor:
    """Return a contiguous BF16 [128, 128] Hadamard matrix aligned to kernel tile order."""
    if hadamard_is_prepared or not apply_rope or is_neox_style:
        if hadamard.dtype == torch.bfloat16 and hadamard.is_contiguous():
            return hadamard
        return hadamard.to(torch.bfloat16).contiguous()
    return prepare_interleaved_hadamard_128(hadamard)


@triton.jit
def hadamard_3dot_bf16(a_bf16, b_bf16, nope_bf16, h_ptr):
    """Segmented 2-D 16x128 Hadamard transform aligned to BF16 matmul rounding."""
    offs_32 = tl.arange(0, 32)
    offs_64 = tl.arange(0, 64)
    offs_128 = tl.arange(0, 128)
    h0 = tl.load(h_ptr + offs_32[:, None] * 128 + offs_128[None, :])
    h1 = tl.load(h_ptr + (32 + offs_32)[:, None] * 128 + offs_128[None, :])
    hn = tl.load(h_ptr + (64 + offs_64)[:, None] * 128 + offs_128[None, :])
    v = tl.dot(a_bf16, h0) + tl.dot(b_bf16, h1) + tl.dot(nope_bf16, hn)
    return v.to(tl.bfloat16).to(tl.float32)


@triton.jit
def quantize_int8_tile(x_fp32, inv_col):
    """Symmetric per-row INT8 quantization (round half away from zero, clamp [-127, 127])."""
    scaled = x_fp32 * inv_col
    rounded = tl.where(
        scaled >= 0.0,
        tl.floor(scaled + 0.5),
        -tl.floor(-scaled + 0.5),
    )
    return tl.minimum(tl.maximum(rounded, -127.0), 127.0).to(tl.int8)
