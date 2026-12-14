"""Triton implementation of fused DSA Indexer Q-path RoPE + Hadamard + INT8 quant."""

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

__all__ = ["fused_indexer_q_rope_hadamard_quant"]


@triton.jit(
    do_not_specialize=[
        "q_tok_stride",
        "q_head_stride",
        "out_stride_m",
        "cos_sin_stride_m",
    ]
)
def _q_full_tok16_kernel(
    q_ptr,
    positions_ptr,
    cos_sin_ptr,
    h_ptr,
    out_ptr,
    out_scale_ptr,
    q_tok_stride,
    q_head_stride,
    out_stride_m,
    cos_sin_stride_m,
    HEAD_TILES: tl.constexpr,
    APPLY_ROPE: tl.constexpr,
    IS_NEOX: tl.constexpr,
    DO_QUANT: tl.constexpr,
    APPLY_HADAMARD: tl.constexpr,
    SCALE_IS_FP16: tl.constexpr,
):
    """Process 16 heads of a single token (16x128 tile) when n_heads % 16 == 0."""
    pid = tl.program_id(0)
    tok_i64 = (pid // HEAD_TILES).to(tl.int64)
    tile_in_tok = (pid % HEAD_TILES).to(tl.int64)
    h_offs = tile_in_tok * 16 + tl.arange(0, 16).to(tl.int64)

    offs_32 = tl.arange(0, 32)
    offs_64 = tl.arange(0, 64)
    offs_128 = tl.arange(0, 128)

    in_base = q_ptr + tok_i64 * q_tok_stride + h_offs[:, None] * q_head_stride
    out_rows = tok_i64 * (HEAD_TILES * 16) + h_offs
    obase = out_ptr + out_rows[:, None] * out_stride_m

    if IS_NEOX:
        idx0 = offs_32
        idx1 = 32 + offs_32
    else:
        idx0 = 2 * offs_32
        idx1 = 2 * offs_32 + 1

    a = tl.load(in_base + idx0[None, :]).to(tl.float32)
    b = tl.load(in_base + idx1[None, :]).to(tl.float32)
    nope_bf16 = tl.load(in_base + 64 + offs_64[None, :]).to(tl.bfloat16)

    if APPLY_ROPE:
        pos = tl.load(positions_ptr + tok_i64).to(tl.int64)
        cs = cos_sin_ptr + pos * cos_sin_stride_m
        cos = tl.load(cs + offs_32).to(tl.float32)
        sin = tl.load(cs + 32 + offs_32).to(tl.float32)
        a, b = (
            a * cos[None, :] - b * sin[None, :],
            b * cos[None, :] + a * sin[None, :],
        )

    a_bf16 = a.to(tl.bfloat16)
    b_bf16 = b.to(tl.bfloat16)

    if DO_QUANT:
        if APPLY_HADAMARD:
            v = hadamard_3dot_bf16(a_bf16, b_bf16, nope_bf16, h_ptr)
            absmax = tl.max(tl.abs(v), axis=1)
            scale = tl.where(absmax > 0.0, absmax / 127.0, 1.0)
            inv = tl.where(absmax > 0.0, 127.0 / absmax, 0.0)
            val = quantize_int8_tile(v, inv[:, None])
            tl.store(obase + offs_128[None, :], val)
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
            tl.store(obase + idx0[None, :], quantize_int8_tile(af, inv_col))
            tl.store(obase + idx1[None, :], quantize_int8_tile(bf, inv_col))
            tl.store(obase + 64 + offs_64[None, :], quantize_int8_tile(nf, inv_col))

        if SCALE_IS_FP16:
            tl.store(out_scale_ptr + out_rows, scale.to(tl.float16))
        else:
            tl.store(out_scale_ptr + out_rows, scale.to(tl.float32))
    else:
        tl.store(obase + idx0[None, :], a_bf16)
        tl.store(obase + idx1[None, :], b_bf16)
        tl.store(obase + 64 + offs_64[None, :], nope_bf16)


@triton.jit(
    do_not_specialize=[
        "total_rows",
        "q_stride_m",
        "out_stride_m",
        "cos_sin_stride_m",
    ]
)
def _q_full_generic_kernel(
    q_ptr,
    positions_ptr,
    cos_sin_ptr,
    h_ptr,
    out_ptr,
    out_scale_ptr,
    total_rows,
    q_stride_m,
    out_stride_m,
    cos_sin_stride_m,
    N_HEADS: tl.constexpr,
    APPLY_ROPE: tl.constexpr,
    IS_NEOX: tl.constexpr,
    DO_QUANT: tl.constexpr,
    APPLY_HADAMARD: tl.constexpr,
    SCALE_IS_FP16: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """Masked 16-row Q kernel used when n_heads is not a multiple of 16."""
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    mask = rows < total_rows
    rows_i64 = rows.to(tl.int64)

    offs_32 = tl.arange(0, 32)
    offs_64 = tl.arange(0, 64)
    offs_128 = tl.arange(0, 128)
    base = q_ptr + rows_i64[:, None] * q_stride_m
    obase = out_ptr + rows_i64[:, None] * out_stride_m

    if IS_NEOX:
        idx0 = offs_32
        idx1 = 32 + offs_32
    else:
        idx0 = 2 * offs_32
        idx1 = 2 * offs_32 + 1

    a = tl.load(base + idx0[None, :], mask=mask[:, None], other=0.0).to(tl.float32)
    b = tl.load(base + idx1[None, :], mask=mask[:, None], other=0.0).to(tl.float32)
    nope_bf16 = tl.load(
        base + 64 + offs_64[None, :], mask=mask[:, None], other=0.0
    ).to(tl.bfloat16)

    if APPLY_ROPE:
        tok_i64 = (rows // N_HEADS).to(tl.int64)
        pos = tl.load(positions_ptr + tok_i64, mask=mask, other=0).to(tl.int64)
        cs = cos_sin_ptr + pos[:, None] * cos_sin_stride_m
        cos = tl.load(cs + offs_32[None, :], mask=mask[:, None], other=1.0).to(
            tl.float32
        )
        sin = tl.load(cs + 32 + offs_32[None, :], mask=mask[:, None], other=0.0).to(
            tl.float32
        )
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
    """Launch fused Q-path Partial RoPE + Hadamard + Symmetric INT8 Dynamic Quant."""
    del dst_dtype  # Validated as torch.int8 at the public operator boundary.
    bs, n_heads, _ = q.shape
    total_rows = bs * n_heads
    out_dtype = torch.int8 if do_quant else torch.bfloat16

    if total_rows == 0:
        out = torch.empty((bs, n_heads, HEAD_DIM), dtype=out_dtype, device=q.device)
        scale = (
            torch.empty((bs, n_heads), dtype=scale_dtype, device=q.device)
            if do_quant
            else None
        )
        return out, scale

    apply_rope = positions is not None and cos_sin_cache is not None
    if not apply_rope and not do_quant:
        return q.contiguous() if q.is_contiguous() else q.clone(memory_format=torch.contiguous_format), None

    if q.stride(-1) != 1:
        q = q.contiguous()

    out = torch.empty((total_rows, HEAD_DIM), dtype=out_dtype, device=q.device)
    scale = (
        torch.empty((total_rows,), dtype=scale_dtype, device=q.device)
        if do_quant
        else out
    )

    apply_hadamard = do_quant and hadamard is not None
    # Without RoPE, channels [0:64] are never interleaved; keep contiguous [0:32, 32:64]
    # slices so they match the unpermuted Hadamard rows from normalize_hadamard_arg.
    effective_is_neox = is_neox_style or not apply_rope
    h = (
        normalize_hadamard_arg(
            hadamard,
            is_neox_style=effective_is_neox,
            apply_rope=apply_rope,
            hadamard_is_prepared=hadamard_is_prepared,
        )
        if apply_hadamard
        else q
    )
    pos = positions.contiguous() if apply_rope else q
    cs = cos_sin_cache.contiguous() if apply_rope else q
    cs_stride = cs.stride(0) if apply_rope else 0
    scale_is_fp16 = scale_dtype == torch.float16

    # Work around a BiShengIR (triton-ascend 3.2.x) ConvertLinalgRToBinary bug
    # ("getIndexingMaps not implemented") triggered only when unmasked 2-D
    # stride-2 loads (`IS_NEOX=False`) coexist with `tl.dot` (`APPLY_HADAMARD=True`).
    # The masked `_q_full_generic_kernel` lowers cleanly while launching the same
    # 16x128 tile count whenever `n_heads % 16 == 0`.
    use_tok16_kernel = (n_heads % BLOCK_M == 0) and (
        effective_is_neox or not apply_hadamard
    )
    if use_tok16_kernel:
        head_tiles = n_heads // BLOCK_M
        _q_full_tok16_kernel[(bs * head_tiles,)](
            q,
            pos,
            cs,
            h,
            out,
            scale,
            q.stride(0),
            q.stride(1),
            out.stride(0),
            cs_stride,
            HEAD_TILES=head_tiles,
            APPLY_ROPE=apply_rope,
            IS_NEOX=effective_is_neox,
            DO_QUANT=do_quant,
            APPLY_HADAMARD=apply_hadamard,
            SCALE_IS_FP16=scale_is_fp16,
        )
    else:
        if q.stride(0) != n_heads * q.stride(1):
            q = q.contiguous()
        q_stride_m = q.stride(1)
        grid = (triton.cdiv(total_rows, BLOCK_M),)
        _q_full_generic_kernel[grid](
            q,
            pos,
            cs,
            h,
            out,
            scale,
            total_rows,
            q_stride_m,
            out.stride(0),
            cs_stride,
            N_HEADS=n_heads,
            APPLY_ROPE=apply_rope,
            IS_NEOX=effective_is_neox,
            DO_QUANT=do_quant,
            APPLY_HADAMARD=apply_hadamard,
            SCALE_IS_FP16=scale_is_fp16,
            BLOCK_M=BLOCK_M,
        )

    return out.view(bs, n_heads, HEAD_DIM), (
        scale.view(bs, n_heads) if do_quant else None
    )
