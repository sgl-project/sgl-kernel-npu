"""Triton implementation of fused DSA Indexer K-path Norm + RoPE + Hadamard + INT8 quant."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from .indexer_utils import (
    BLOCK_M,
    HEAD_DIM,
    hadamard_3dot_bf16,
    normalize_hadamard_arg,
    quantize_int8_tile,
)

__all__ = ["fused_indexer_k_norm_rope_hadamard_quant"]


@triton.jit(
    do_not_specialize=[
        "bs",
        "k_stride_m",
        "out_stride_m",
        "cos_sin_stride_m",
        "eps",
    ]
)
def _k_full_kernel(
    k_ptr,
    norm_w_ptr,
    norm_b_ptr,
    positions_ptr,
    cos_sin_ptr,
    h_ptr,
    out_ptr,
    out_scale_ptr,
    bs,
    k_stride_m,
    out_stride_m,
    cos_sin_stride_m,
    eps,
    IS_RMS_NORM: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    APPLY_ROPE: tl.constexpr,
    IS_NEOX: tl.constexpr,
    DO_QUANT: tl.constexpr,
    APPLY_HADAMARD: tl.constexpr,
    SCALE_IS_FP16: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """Fused K-path RMSNorm/LayerNorm + Partial RoPE + Hadamard + Symmetric INT8 Quant."""
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    mask = rows < bs
    rows_i64 = rows.to(tl.int64)

    offs_32 = tl.arange(0, 32)
    offs_64 = tl.arange(0, 64)
    offs_128 = tl.arange(0, 128)
    base = k_ptr + rows_i64[:, None] * k_stride_m
    obase = out_ptr + rows_i64[:, None] * out_stride_m

    if IS_NEOX:
        idx0 = offs_32
        idx1 = 32 + offs_32
    else:
        idx0 = 2 * offs_32
        idx1 = 2 * offs_32 + 1

    # Load [idx0, idx1, 64..127] once: they partition {0..127} exactly, so
    # mean/variance are computed directly without a redundant full-row load.
    a = tl.load(base + idx0[None, :], mask=mask[:, None], other=0.0).to(tl.float32)
    b = tl.load(base + idx1[None, :], mask=mask[:, None], other=0.0).to(tl.float32)
    nope = tl.load(base + 64 + offs_64[None, :], mask=mask[:, None], other=0.0).to(
        tl.float32
    )

    w0 = tl.load(norm_w_ptr + idx0).to(tl.float32)
    w1 = tl.load(norm_w_ptr + idx1).to(tl.float32)
    wn = tl.load(norm_w_ptr + 64 + offs_64).to(tl.float32)

    if IS_RMS_NORM:
        sum_sq = (
            tl.sum(a * a, axis=1)
            + tl.sum(b * b, axis=1)
            + tl.sum(nope * nope, axis=1)
        )
        rstd = tl.rsqrt(sum_sq / 128.0 + eps)
        a = a * rstd[:, None] * w0[None, :]
        b = b * rstd[:, None] * w1[None, :]
        nope = nope * rstd[:, None] * wn[None, :]
    else:
        mean = (
            tl.sum(a, axis=1) + tl.sum(b, axis=1) + tl.sum(nope, axis=1)
        ) / 128.0
        da = a - mean[:, None]
        db = b - mean[:, None]
        dn = nope - mean[:, None]
        var = (
            tl.sum(da * da, axis=1)
            + tl.sum(db * db, axis=1)
            + tl.sum(dn * dn, axis=1)
        ) / 128.0
        rstd = tl.rsqrt(var + eps)
        a = da * rstd[:, None] * w0[None, :]
        b = db * rstd[:, None] * w1[None, :]
        nope = dn * rstd[:, None] * wn[None, :]
        if HAS_BIAS:
            b0 = tl.load(norm_b_ptr + idx0).to(tl.float32)
            b1 = tl.load(norm_b_ptr + idx1).to(tl.float32)
            bn = tl.load(norm_b_ptr + 64 + offs_64).to(tl.float32)
            a = a + b0[None, :]
            b = b + b1[None, :]
            nope = nope + bn[None, :]

    # Match eager k_norm(k_proj) -> bfloat16 rounding boundary before RoPE.
    nope_bf16 = nope.to(tl.bfloat16)
    if APPLY_ROPE:
        a = a.to(tl.bfloat16).to(tl.float32)
        b = b.to(tl.bfloat16).to(tl.float32)
        pos = tl.load(positions_ptr + rows_i64, mask=mask, other=0).to(tl.int64)
        cs = cos_sin_ptr + pos[:, None] * cos_sin_stride_m
        cos = tl.load(cs + offs_32[None, :], mask=mask[:, None], other=1.0).to(
            tl.float32
        )
        sin = tl.load(
            cs + 32 + offs_32[None, :], mask=mask[:, None], other=0.0
        ).to(tl.float32)
        a, b = a * cos - b * sin, b * cos + a * sin

    a_bf16 = a.to(tl.bfloat16)
    b_bf16 = b.to(tl.bfloat16)

    if DO_QUANT:
        if APPLY_HADAMARD:
            v = hadamard_3dot_bf16(a_bf16, b_bf16, nope_bf16, h_ptr)
            absmax = tl.max(tl.abs(v), axis=1)
            scale = tl.where(absmax > 0.0, absmax / 127.0, 1.0)
            inv = tl.where(absmax > 0.0, 127.0 / absmax, 0.0)
            val = quantize_int8_tile(v, inv[:, None])
            tl.store(obase + offs_128[None, :], val, mask=mask[:, None])
        else:
            af, bf, nf = (
                a_bf16.to(tl.float32),
                b_bf16.to(tl.float32),
                nope_bf16.to(tl.float32),
            )
            absmax = tl.maximum(
                tl.maximum(tl.max(tl.abs(af), axis=1), tl.max(tl.abs(bf), axis=1)),
                tl.max(tl.abs(nf), axis=1),
            )
            scale = tl.where(absmax > 0.0, absmax / 127.0, 1.0)
            inv_col = tl.where(absmax > 0.0, 127.0 / absmax, 0.0)[:, None]
            tl.store(
                obase + idx0[None, :],
                quantize_int8_tile(af, inv_col),
                mask=mask[:, None],
            )
            tl.store(
                obase + idx1[None, :],
                quantize_int8_tile(bf, inv_col),
                mask=mask[:, None],
            )
            tl.store(
                obase + 64 + offs_64[None, :],
                quantize_int8_tile(nf, inv_col),
                mask=mask[:, None],
            )

        if SCALE_IS_FP16:
            tl.store(out_scale_ptr + rows_i64, scale.to(tl.float16), mask=mask)
        else:
            tl.store(out_scale_ptr + rows_i64, scale.to(tl.float32), mask=mask)
    else:
        tl.store(obase + idx0[None, :], a_bf16, mask=mask[:, None])
        tl.store(obase + idx1[None, :], b_bf16, mask=mask[:, None])
        tl.store(obase + 64 + offs_64[None, :], nope_bf16, mask=mask[:, None])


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
    """Launch fused K-path Norm + RoPE + Hadamard + Symmetric INT8 Dynamic Quant."""
    del dst_dtype  # Validated as torch.int8 at the public operator boundary.
    k2 = k_proj if k_proj.ndim == 2 else k_proj[:, 0, :]
    if k2.stride(-1) != 1:
        k2 = k2.contiguous()

    bs = k2.shape[0]
    out_dtype = torch.int8 if do_quant else torch.bfloat16
    out = torch.empty((bs, HEAD_DIM), dtype=out_dtype, device=k_proj.device)
    if bs == 0:
        scale_empty = (
            torch.empty((0,), dtype=scale_dtype, device=k_proj.device)
            if do_quant
            else None
        )
        return out.view(0, 1, HEAD_DIM), scale_empty

    norm_w = norm_weight.contiguous()
    has_bias = norm_bias is not None and not is_rms_norm
    bias = norm_bias.contiguous() if has_bias else norm_w

    apply_rope = positions is not None and cos_sin_cache is not None
    pos = positions.contiguous() if apply_rope else k2
    cs = cos_sin_cache.contiguous() if apply_rope else k2
    cs_stride = cs.stride(0) if apply_rope else 0

    apply_hadamard = do_quant and hadamard is not None
    # Without RoPE, channels [0:64] are not interleaved; load contiguous [0:32, 32:64]
    # slices to align with the unpermuted Hadamard rows from normalize_hadamard_arg.
    effective_is_neox = is_neox_style or not apply_rope
    h = (
        normalize_hadamard_arg(
            hadamard,
            is_neox_style=effective_is_neox,
            apply_rope=apply_rope,
            hadamard_is_prepared=hadamard_is_prepared,
        )
        if apply_hadamard
        else k2
    )
    scale = (
        torch.empty((bs,), dtype=scale_dtype, device=k_proj.device)
        if do_quant
        else out
    )

    grid = (triton.cdiv(bs, BLOCK_M),)
    _k_full_kernel[grid](
        k2,
        norm_w,
        bias,
        pos,
        cs,
        h,
        out,
        scale,
        bs,
        k2.stride(0),
        out.stride(0),
        cs_stride,
        float(eps),
        IS_RMS_NORM=is_rms_norm,
        HAS_BIAS=has_bias,
        APPLY_ROPE=apply_rope,
        IS_NEOX=effective_is_neox,
        DO_QUANT=do_quant,
        APPLY_HADAMARD=apply_hadamard,
        SCALE_IS_FP16=scale_dtype == torch.float16,
        BLOCK_M=BLOCK_M,
    )
    return out.view(bs, 1, HEAD_DIM), (scale if do_quant else None)
