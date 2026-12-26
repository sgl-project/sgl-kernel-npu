from typing import Optional

import torch
import triton
import triton.language as tl
import triton.language.extra.cann.extension as al
from sgl_kernel_npu.implementation.triton.utils.triton_utils import (
    get_device_properties,
)

from .norm_utils import validate_split_qkv, validate_split_qkvgate

_MAX_GRID_DIM = 65535
_MAX_BLOCK_M = 16


def _needs_small_head_fallback(
    head_dim: int,
    rope_dim: int,
    input_elem_size: int,
    sin_elem_size: int,
    cos_elem_size: int,
    q_weight_elem_size: Optional[int] = None,
    k_weight_elem_size: Optional[int] = None,
    q_bias_elem_size: Optional[int] = None,
    k_bias_elem_size: Optional[int] = None,
) -> bool:
    """Return True when any UB vector/slice buffer is not 32-byte aligned on Ascend.

    Ascend AIV vector instructions (`vconv`, `extract_slice`, `insert_slice`,
    2D masked DMA) require 32-byte aligned UB addresses (errcode 0x800 / 507035).
    Checking 32-byte alignment on `HALF_ROPE_DIM` (FP32 + sin/cos dtypes) and
    `HEAD_DIM` (FP32 + input/weight/bias dtypes) guarantees every UB buffer in
    both single-row and multi-row fused kernels is 32-byte aligned while keeping
    all production LLM shapes (e.g. D in {64, 128, 256}, R in {32, 64, 128, 256})
    on the fused fast path; sub-32B edge shapes use the 1D unit-stride fallback.
    """
    half_rope = rope_dim // 2
    if half_rope < 16 or half_rope % 8 != 0 or head_dim < 16 or head_dim % 8 != 0:
        return True
    if (half_rope * sin_elem_size) % 32 != 0 or (half_rope * cos_elem_size) % 32 != 0:
        return True
    if (head_dim * input_elem_size) % 32 != 0:
        return True
    for elem_size in (
        q_weight_elem_size,
        k_weight_elem_size,
        q_bias_elem_size,
        k_bias_elem_size,
    ):
        if elem_size is not None and (head_dim * elem_size) % 32 != 0:
            return True
    return False


def _scale_for_ub_alignment(
    q_cap: int,
    qk_cap: int,
    head_dim: int,
    rope_dim: int,
    dtype: torch.dtype,
    gated: bool,
) -> tuple[int, int]:
    """Scale element caps for 32-byte UB row alignment on small head/rope widths."""
    aligned_d = ((head_dim + 7) // 8) * 8
    aligned_rope = 2 * (((rope_dim // 2 + 7) // 8) * 8)
    eff_d = max(aligned_d, aligned_rope)
    if gated and dtype != torch.float32:
        eff_d = max(eff_d, ((head_dim + 15) // 16) * 8)
    if eff_d > head_dim:
        q_cap = max(head_dim, q_cap * head_dim // eff_d)
        qk_cap = max(head_dim * 2, qk_cap * head_dim // eff_d)
    return q_cap, qk_cap


def _select_ub_budget_nongated(
    dtype: torch.dtype,
    head_dim: int,
    rope_dim: int,
    is_neox_style: bool,
) -> tuple[int, int]:
    """Return (max_q_elems, max_qk_elems) keeping multibuffered UB within 192 KiB."""
    if dtype == torch.float32 or not is_neox_style:
        q_cap, qk_cap = 2048, 2560
    else:
        q_cap, qk_cap = 4096, 5120
    return _scale_for_ub_alignment(
        q_cap, qk_cap, head_dim, rope_dim, dtype, gated=False
    )


def _select_ub_budget_gated(
    dtype: torch.dtype,
    q_hidden_size: int,
    kv_hidden_size: int,
    head_dim: int,
    rope_dim: int,
    multirow: bool,
) -> tuple[int, int]:
    """Return (max_q_elems, max_qk_elems) for fused Q+gate kernels (native gate)."""
    if dtype == torch.float32:
        q_cap, qk_cap = 1024, 1536
    elif multirow:
        if rope_dim <= head_dim // 2:
            q_cap, qk_cap = 2048, 3072
        else:
            q_cap, qk_cap = 1024, 1536
    elif rope_dim <= head_dim // 2 and kv_hidden_size <= q_hidden_size // 2:
        # Partial-RoPE GQA (e.g. Qwen3-Next/3.5 D=256, R=64) fits single-column 4K.
        q_cap, qk_cap = 4096, 4608
    else:
        q_cap, qk_cap = 2048, 3072
    return _scale_for_ub_alignment(q_cap, qk_cap, head_dim, rope_dim, dtype, gated=True)


def _choose_n_cols(
    batch_size: int,
    q_hidden_size: int,
    kv_hidden_size: int,
    head_dim: int,
    max_cores: int,
    max_q_elems: int,
    max_qk_elems: int,
) -> int:
    """Pick a divisor of kv_heads fitting UB while maximizing Vector Core usage."""
    kv_heads = kv_hidden_size // head_dim
    divs = [c for c in range(1, min(kv_heads, _MAX_GRID_DIM) + 1) if kv_heads % c == 0]
    valid_divs = [
        c
        for c in divs
        if (q_hidden_size // c) <= max_q_elems
        and ((q_hidden_size + kv_hidden_size) // c) <= max_qk_elems
    ]
    min_cols = valid_divs[0] if valid_divs else divs[-1]
    if batch_size >= max_cores:
        return min_cols
    best_cols = min_cols
    best_cores = min(batch_size, max(1, max_cores // min_cols)) * min_cols
    for c in divs:
        if c < min_cols:
            continue
        if c > max_cores:
            break
        cores = min(batch_size, max(1, max_cores // c)) * c
        if cores > best_cores:
            best_cores = cores
            best_cols = c
    return best_cols


def _choose_block_m(
    batch_size: int,
    q_hidden_size: int,
    kv_hidden_size: int,
    max_cores: int,
    max_mr_q_elems: int,
    max_mr_qk_elems: int,
) -> int:
    """Select power-of-2 multi-row tile size when narrow Q+KV fits multiple rows."""
    qk_hidden = q_hidden_size + kv_hidden_size
    if (
        q_hidden_size > max_mr_q_elems // 2
        or qk_hidden > max_mr_qk_elems // 2
        or batch_size < max_cores * 2
    ):
        return 1
    max_m_q = max(1, max_mr_q_elems // q_hidden_size)
    max_m_qk = max(1, max_mr_qk_elems // qk_hidden)
    max_m_cores = max(1, batch_size // max_cores)
    raw_m = min(max_m_q, max_m_qk, max_m_cores, _MAX_BLOCK_M)
    return 1 << (raw_m.bit_length() - 1)


@triton.jit(do_not_specialize=["batch_size", "eps"])
def split_qkv_rmsnorm_rope_kernel(
    input_ptr,
    sin_ptr,
    cos_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    q_weight_ptr,
    q_bias_ptr,
    k_weight_ptr,
    k_bias_ptr,
    batch_size,
    eps,
    q_hidden_size: tl.constexpr,
    kv_hidden_size: tl.constexpr,
    total_hidden_size: tl.constexpr,
    Q_BLOCK_SIZE: tl.constexpr,
    KV_BLOCK_SIZE: tl.constexpr,
    Q_HEADS_BLK: tl.constexpr,
    KV_HEADS_BLK: tl.constexpr,
    BIAS: tl.constexpr,
    NORMS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    HALF_ROPE_DIM: tl.constexpr,
    DO_HALF: tl.constexpr,
):
    """Single-pass persistent Q+K+V split, optional RMSNorm, and in-place RoPE."""
    row_pid = tl.program_id(0)
    col_pid = tl.program_id(1)
    row_step = tl.num_programs(0)

    d_offs = tl.arange(0, HEAD_DIM)
    if NORMS:
        q_w = tl.load(q_weight_ptr + d_offs).to(tl.float32)
        k_w = tl.load(k_weight_ptr + d_offs).to(tl.float32)
    if BIAS:
        q_b = tl.load(q_bias_ptr + d_offs).to(tl.float32)
        k_b = tl.load(k_bias_ptr + d_offs).to(tl.float32)

    q_col = tl.cast(col_pid, tl.int64) * Q_BLOCK_SIZE + tl.arange(0, Q_BLOCK_SIZE)
    kv_col = tl.cast(col_pid, tl.int64) * KV_BLOCK_SIZE + tl.arange(0, KV_BLOCK_SIZE)
    half_offs = tl.arange(0, HALF_ROPE_DIM)

    q_ty = q_ptr.dtype.element_ty
    k_ty = k_ptr.dtype.element_ty

    for row_idx in tl.range(row_pid, batch_size, row_step):
        row_i64 = tl.cast(row_idx, tl.int64)
        in_base = row_i64 * total_hidden_size
        sc_base = row_i64 * ROPE_DIM

        # Load sin/cos once per token and share across Q and K.
        if DO_HALF:
            sin1 = (
                tl.load(sin_ptr + sc_base + half_offs)
                .to(tl.float32)
                .reshape(1, HALF_ROPE_DIM)
            )
            sin2 = (
                tl.load(sin_ptr + sc_base + HALF_ROPE_DIM + half_offs)
                .to(tl.float32)
                .reshape(1, HALF_ROPE_DIM)
            )
            cos1 = (
                tl.load(cos_ptr + sc_base + half_offs)
                .to(tl.float32)
                .reshape(1, HALF_ROPE_DIM)
            )
            cos2 = (
                tl.load(cos_ptr + sc_base + HALF_ROPE_DIM + half_offs)
                .to(tl.float32)
                .reshape(1, HALF_ROPE_DIM)
            )
        else:
            # GPT-J consumes only the first half of the sin/cos tables.
            sin_h = (
                tl.load(sin_ptr + sc_base + half_offs)
                .to(tl.float32)
                .reshape(1, HALF_ROPE_DIM)
            )
            cos_h = (
                tl.load(cos_ptr + sc_base + half_offs)
                .to(tl.float32)
                .reshape(1, HALF_ROPE_DIM)
            )

        # Q
        q_vals = (
            tl.load(input_ptr + in_base + q_col)
            .to(tl.float32)
            .reshape(Q_HEADS_BLK, HEAD_DIM)
        )
        if NORMS:
            q_var = tl.sum(q_vals * q_vals, axis=1) / HEAD_DIM
            q_rstd = tl.rsqrt(q_var + eps).reshape(Q_HEADS_BLK, 1)
            q_vals = q_vals * q_rstd * q_w[None, :]
            if BIAS:
                q_vals = q_vals + q_b[None, :]
        if DO_HALF:
            qx1 = al.extract_slice(
                q_vals,
                offsets=(0, 0),
                sizes=(Q_HEADS_BLK, HALF_ROPE_DIM),
                strides=(1, 1),
            )
            qx2 = al.extract_slice(
                q_vals,
                offsets=(0, HALF_ROPE_DIM),
                sizes=(Q_HEADS_BLK, HALF_ROPE_DIM),
                strides=(1, 1),
            )
            qo1 = qx1 * cos1 - qx2 * sin1
            qo2 = qx2 * cos2 + qx1 * sin2
            q_vals = al.insert_slice(
                q_vals,
                qo1,
                offsets=(0, 0),
                sizes=(Q_HEADS_BLK, HALF_ROPE_DIM),
                strides=(1, 1),
            )
            q_vals = al.insert_slice(
                q_vals,
                qo2,
                offsets=(0, HALF_ROPE_DIM),
                sizes=(Q_HEADS_BLK, HALF_ROPE_DIM),
                strides=(1, 1),
            )
        else:
            qx1 = al.extract_slice(
                q_vals,
                offsets=(0, 0),
                sizes=(Q_HEADS_BLK, HALF_ROPE_DIM),
                strides=(1, 2),
            )
            qx2 = al.extract_slice(
                q_vals,
                offsets=(0, 1),
                sizes=(Q_HEADS_BLK, HALF_ROPE_DIM),
                strides=(1, 2),
            )
            qo1 = qx1 * cos_h - qx2 * sin_h
            qo2 = qx2 * cos_h + qx1 * sin_h
            q_vals = al.insert_slice(
                q_vals,
                qo1,
                offsets=(0, 0),
                sizes=(Q_HEADS_BLK, HALF_ROPE_DIM),
                strides=(1, 2),
            )
            q_vals = al.insert_slice(
                q_vals,
                qo2,
                offsets=(0, 1),
                sizes=(Q_HEADS_BLK, HALF_ROPE_DIM),
                strides=(1, 2),
            )
        tl.store(
            q_ptr + row_i64 * q_hidden_size + q_col,
            q_vals.reshape(Q_BLOCK_SIZE).to(q_ty),
        )

        # K
        k_vals = (
            tl.load(input_ptr + in_base + q_hidden_size + kv_col)
            .to(tl.float32)
            .reshape(KV_HEADS_BLK, HEAD_DIM)
        )
        if NORMS:
            k_var = tl.sum(k_vals * k_vals, axis=1) / HEAD_DIM
            k_rstd = tl.rsqrt(k_var + eps).reshape(KV_HEADS_BLK, 1)
            k_vals = k_vals * k_rstd * k_w[None, :]
            if BIAS:
                k_vals = k_vals + k_b[None, :]
        if DO_HALF:
            kx1 = al.extract_slice(
                k_vals,
                offsets=(0, 0),
                sizes=(KV_HEADS_BLK, HALF_ROPE_DIM),
                strides=(1, 1),
            )
            kx2 = al.extract_slice(
                k_vals,
                offsets=(0, HALF_ROPE_DIM),
                sizes=(KV_HEADS_BLK, HALF_ROPE_DIM),
                strides=(1, 1),
            )
            ko1 = kx1 * cos1 - kx2 * sin1
            ko2 = kx2 * cos2 + kx1 * sin2
            k_vals = al.insert_slice(
                k_vals,
                ko1,
                offsets=(0, 0),
                sizes=(KV_HEADS_BLK, HALF_ROPE_DIM),
                strides=(1, 1),
            )
            k_vals = al.insert_slice(
                k_vals,
                ko2,
                offsets=(0, HALF_ROPE_DIM),
                sizes=(KV_HEADS_BLK, HALF_ROPE_DIM),
                strides=(1, 1),
            )
        else:
            kx1 = al.extract_slice(
                k_vals,
                offsets=(0, 0),
                sizes=(KV_HEADS_BLK, HALF_ROPE_DIM),
                strides=(1, 2),
            )
            kx2 = al.extract_slice(
                k_vals,
                offsets=(0, 1),
                sizes=(KV_HEADS_BLK, HALF_ROPE_DIM),
                strides=(1, 2),
            )
            ko1 = kx1 * cos_h - kx2 * sin_h
            ko2 = kx2 * cos_h + kx1 * sin_h
            k_vals = al.insert_slice(
                k_vals,
                ko1,
                offsets=(0, 0),
                sizes=(KV_HEADS_BLK, HALF_ROPE_DIM),
                strides=(1, 2),
            )
            k_vals = al.insert_slice(
                k_vals,
                ko2,
                offsets=(0, 1),
                sizes=(KV_HEADS_BLK, HALF_ROPE_DIM),
                strides=(1, 2),
            )
        kv_out_base = row_i64 * kv_hidden_size
        tl.store(
            k_ptr + kv_out_base + kv_col,
            k_vals.reshape(KV_BLOCK_SIZE).to(k_ty),
        )

        # V (native dtype copy)
        v_vals = tl.load(input_ptr + in_base + q_hidden_size + kv_hidden_size + kv_col)
        tl.store(v_ptr + kv_out_base + kv_col, v_vals)


@triton.jit(do_not_specialize=["batch_size", "num_blocks", "eps"])
def _split_qkv_rmsnorm_rope_multirow_kernel(
    input_ptr,
    sin_ptr,
    cos_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    q_weight_ptr,
    q_bias_ptr,
    k_weight_ptr,
    k_bias_ptr,
    batch_size,
    num_blocks,
    eps,
    q_hidden_size: tl.constexpr,
    kv_hidden_size: tl.constexpr,
    total_hidden_size: tl.constexpr,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    BIAS: tl.constexpr,
    NORMS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    HALF_ROPE_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """Multi-row persistent NeoX-RoPE kernel for narrow TP widths."""
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    d_offs = tl.arange(0, HEAD_DIM)
    if NORMS:
        q_w = tl.load(q_weight_ptr + d_offs).to(tl.float32)
        k_w = tl.load(k_weight_ptr + d_offs).to(tl.float32)
    if BIAS:
        q_b = tl.load(q_bias_ptr + d_offs).to(tl.float32)
        k_b = tl.load(k_bias_ptr + d_offs).to(tl.float32)

    m_local = tl.arange(0, BLOCK_M)
    q_offs = tl.arange(0, q_hidden_size)
    kv_offs = tl.arange(0, kv_hidden_size)
    half_offs = tl.arange(0, HALF_ROPE_DIM)
    q_ty = q_ptr.dtype.element_ty
    k_ty = k_ptr.dtype.element_ty

    for blk in tl.range(pid, num_blocks, num_progs):
        row_ids = tl.cast(blk, tl.int64) * BLOCK_M + m_local.to(tl.int64)
        row_mask = row_ids < batch_size
        mask_2d = row_mask[:, None]
        in_base = row_ids[:, None] * total_hidden_size
        sc_base = row_ids[:, None] * ROPE_DIM

        sin1 = (
            tl.load(sin_ptr + sc_base + half_offs[None, :], mask=mask_2d, other=0.0)
            .to(tl.float32)
            .reshape(BLOCK_M, 1, HALF_ROPE_DIM)
        )
        sin2 = (
            tl.load(
                sin_ptr + sc_base + HALF_ROPE_DIM + half_offs[None, :],
                mask=mask_2d,
                other=0.0,
            )
            .to(tl.float32)
            .reshape(BLOCK_M, 1, HALF_ROPE_DIM)
        )
        cos1 = (
            tl.load(cos_ptr + sc_base + half_offs[None, :], mask=mask_2d, other=0.0)
            .to(tl.float32)
            .reshape(BLOCK_M, 1, HALF_ROPE_DIM)
        )
        cos2 = (
            tl.load(
                cos_ptr + sc_base + HALF_ROPE_DIM + half_offs[None, :],
                mask=mask_2d,
                other=0.0,
            )
            .to(tl.float32)
            .reshape(BLOCK_M, 1, HALF_ROPE_DIM)
        )

        # Q
        q_vals = (
            tl.load(input_ptr + in_base + q_offs[None, :], mask=mask_2d, other=0.0)
            .to(tl.float32)
            .reshape(BLOCK_M, Q_HEADS, HEAD_DIM)
        )
        if NORMS:
            q_var = tl.sum(q_vals * q_vals, axis=2) / HEAD_DIM
            q_rstd = tl.rsqrt(q_var + eps).reshape(BLOCK_M, Q_HEADS, 1)
            q_vals = q_vals * q_rstd * q_w[None, None, :]
            if BIAS:
                q_vals = q_vals + q_b[None, None, :]
        qx1 = al.extract_slice(
            q_vals,
            offsets=(0, 0, 0),
            sizes=(BLOCK_M, Q_HEADS, HALF_ROPE_DIM),
            strides=(1, 1, 1),
        )
        qx2 = al.extract_slice(
            q_vals,
            offsets=(0, 0, HALF_ROPE_DIM),
            sizes=(BLOCK_M, Q_HEADS, HALF_ROPE_DIM),
            strides=(1, 1, 1),
        )
        qo1 = qx1 * cos1 - qx2 * sin1
        qo2 = qx2 * cos2 + qx1 * sin2
        q_vals = al.insert_slice(
            q_vals,
            qo1,
            offsets=(0, 0, 0),
            sizes=(BLOCK_M, Q_HEADS, HALF_ROPE_DIM),
            strides=(1, 1, 1),
        )
        q_vals = al.insert_slice(
            q_vals,
            qo2,
            offsets=(0, 0, HALF_ROPE_DIM),
            sizes=(BLOCK_M, Q_HEADS, HALF_ROPE_DIM),
            strides=(1, 1, 1),
        )
        tl.store(
            q_ptr + row_ids[:, None] * q_hidden_size + q_offs[None, :],
            q_vals.reshape(BLOCK_M, q_hidden_size).to(q_ty),
            mask=mask_2d,
        )

        # K
        k_vals = (
            tl.load(
                input_ptr + in_base + q_hidden_size + kv_offs[None, :],
                mask=mask_2d,
                other=0.0,
            )
            .to(tl.float32)
            .reshape(BLOCK_M, KV_HEADS, HEAD_DIM)
        )
        if NORMS:
            k_var = tl.sum(k_vals * k_vals, axis=2) / HEAD_DIM
            k_rstd = tl.rsqrt(k_var + eps).reshape(BLOCK_M, KV_HEADS, 1)
            k_vals = k_vals * k_rstd * k_w[None, None, :]
            if BIAS:
                k_vals = k_vals + k_b[None, None, :]
        kx1 = al.extract_slice(
            k_vals,
            offsets=(0, 0, 0),
            sizes=(BLOCK_M, KV_HEADS, HALF_ROPE_DIM),
            strides=(1, 1, 1),
        )
        kx2 = al.extract_slice(
            k_vals,
            offsets=(0, 0, HALF_ROPE_DIM),
            sizes=(BLOCK_M, KV_HEADS, HALF_ROPE_DIM),
            strides=(1, 1, 1),
        )
        ko1 = kx1 * cos1 - kx2 * sin1
        ko2 = kx2 * cos2 + kx1 * sin2
        k_vals = al.insert_slice(
            k_vals,
            ko1,
            offsets=(0, 0, 0),
            sizes=(BLOCK_M, KV_HEADS, HALF_ROPE_DIM),
            strides=(1, 1, 1),
        )
        k_vals = al.insert_slice(
            k_vals,
            ko2,
            offsets=(0, 0, HALF_ROPE_DIM),
            sizes=(BLOCK_M, KV_HEADS, HALF_ROPE_DIM),
            strides=(1, 1, 1),
        )
        kv_out_base = row_ids[:, None] * kv_hidden_size
        tl.store(
            k_ptr + kv_out_base + kv_offs[None, :],
            k_vals.reshape(BLOCK_M, kv_hidden_size).to(k_ty),
            mask=mask_2d,
        )

        # V (native dtype copy)
        v_vals = tl.load(
            input_ptr + in_base + q_hidden_size + kv_hidden_size + kv_offs[None, :],
            mask=mask_2d,
            other=0.0,
        )
        tl.store(v_ptr + kv_out_base + kv_offs[None, :], v_vals, mask=mask_2d)


@triton.jit(do_not_specialize=["batch_size", "eps"])
def _split_qkv_rmsnorm_rope_1d_fallback_kernel(
    input_ptr,
    sin_ptr,
    cos_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    q_weight_ptr,
    q_bias_ptr,
    k_weight_ptr,
    k_bias_ptr,
    batch_size,
    eps,
    q_hidden_size: tl.constexpr,
    kv_hidden_size: tl.constexpr,
    total_hidden_size: tl.constexpr,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    BIAS: tl.constexpr,
    NORMS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    HALF_ROPE_DIM: tl.constexpr,
    DO_HALF: tl.constexpr,
    HAS_TAIL: tl.constexpr,
    D_BLOCK: tl.constexpr,
    ROPE_BLOCK: tl.constexpr,
    HALF_BLOCK: tl.constexpr,
    TAIL_BLOCK: tl.constexpr,
):
    """1D unit-stride per-head fallback for sub-32B head/rope edge shapes."""
    row_pid = tl.program_id(0)
    row_step = tl.num_programs(0)

    tail_dim: tl.constexpr = HEAD_DIM - ROPE_DIM
    d_offs = tl.arange(0, D_BLOCK)
    d_mask = d_offs < HEAD_DIM
    t_offs = tl.arange(0, TAIL_BLOCK)
    t_mask = t_offs < tail_dim

    if DO_HALF:
        h_offs = tl.arange(0, HALF_BLOCK)
        h_mask = h_offs < HALF_ROPE_DIM
        if NORMS:
            qw1 = tl.load(q_weight_ptr + h_offs, mask=h_mask, other=0.0).to(tl.float32)
            qw2 = tl.load(
                q_weight_ptr + HALF_ROPE_DIM + h_offs, mask=h_mask, other=0.0
            ).to(tl.float32)
            kw1 = tl.load(k_weight_ptr + h_offs, mask=h_mask, other=0.0).to(tl.float32)
            kw2 = tl.load(
                k_weight_ptr + HALF_ROPE_DIM + h_offs, mask=h_mask, other=0.0
            ).to(tl.float32)
            if HAS_TAIL:
                qwt = tl.load(
                    q_weight_ptr + ROPE_DIM + t_offs, mask=t_mask, other=0.0
                ).to(tl.float32)
                kwt = tl.load(
                    k_weight_ptr + ROPE_DIM + t_offs, mask=t_mask, other=0.0
                ).to(tl.float32)
        if BIAS:
            qb1 = tl.load(q_bias_ptr + h_offs, mask=h_mask, other=0.0).to(tl.float32)
            qb2 = tl.load(
                q_bias_ptr + HALF_ROPE_DIM + h_offs, mask=h_mask, other=0.0
            ).to(tl.float32)
            kb1 = tl.load(k_bias_ptr + h_offs, mask=h_mask, other=0.0).to(tl.float32)
            kb2 = tl.load(
                k_bias_ptr + HALF_ROPE_DIM + h_offs, mask=h_mask, other=0.0
            ).to(tl.float32)
            if HAS_TAIL:
                qbt = tl.load(
                    q_bias_ptr + ROPE_DIM + t_offs, mask=t_mask, other=0.0
                ).to(tl.float32)
                kbt = tl.load(
                    k_bias_ptr + ROPE_DIM + t_offs, mask=t_mask, other=0.0
                ).to(tl.float32)
    else:
        r_offs = tl.arange(0, ROPE_BLOCK)
        r_mask = r_offs < ROPE_DIM
        partner = tl.where((r_offs % 2) == 0, r_offs + 1, r_offs - 1)
        safe_partner = tl.where(r_mask, partner, 0)
        safe_half = tl.where(r_mask, r_offs // 2, 0)
        sign = tl.where((r_offs % 2) == 0, -1.0, 1.0)
        if NORMS:
            qwr = tl.load(q_weight_ptr + r_offs, mask=r_mask, other=0.0).to(tl.float32)
            qwp = tl.load(q_weight_ptr + safe_partner, mask=r_mask, other=0.0).to(
                tl.float32
            )
            kwr = tl.load(k_weight_ptr + r_offs, mask=r_mask, other=0.0).to(tl.float32)
            kwp = tl.load(k_weight_ptr + safe_partner, mask=r_mask, other=0.0).to(
                tl.float32
            )
            if HAS_TAIL:
                qwt = tl.load(
                    q_weight_ptr + ROPE_DIM + t_offs, mask=t_mask, other=0.0
                ).to(tl.float32)
                kwt = tl.load(
                    k_weight_ptr + ROPE_DIM + t_offs, mask=t_mask, other=0.0
                ).to(tl.float32)
        if BIAS:
            qbr = tl.load(q_bias_ptr + r_offs, mask=r_mask, other=0.0).to(tl.float32)
            qbp = tl.load(q_bias_ptr + safe_partner, mask=r_mask, other=0.0).to(
                tl.float32
            )
            kbr = tl.load(k_bias_ptr + r_offs, mask=r_mask, other=0.0).to(tl.float32)
            kbp = tl.load(k_bias_ptr + safe_partner, mask=r_mask, other=0.0).to(
                tl.float32
            )
            if HAS_TAIL:
                qbt = tl.load(
                    q_bias_ptr + ROPE_DIM + t_offs, mask=t_mask, other=0.0
                ).to(tl.float32)
                kbt = tl.load(
                    k_bias_ptr + ROPE_DIM + t_offs, mask=t_mask, other=0.0
                ).to(tl.float32)

    q_ty = q_ptr.dtype.element_ty
    k_ty = k_ptr.dtype.element_ty

    for row_idx in tl.range(row_pid, batch_size, row_step):
        row_i64 = tl.cast(row_idx, tl.int64)
        in_base = row_i64 * total_hidden_size
        sc_base = row_i64 * ROPE_DIM
        q_out_base = row_i64 * q_hidden_size
        kv_out_base = row_i64 * kv_hidden_size

        if DO_HALF:
            sin1 = tl.load(sin_ptr + sc_base + h_offs, mask=h_mask, other=0.0).to(
                tl.float32
            )
            sin2 = tl.load(
                sin_ptr + sc_base + HALF_ROPE_DIM + h_offs, mask=h_mask, other=0.0
            ).to(tl.float32)
            cos1 = tl.load(cos_ptr + sc_base + h_offs, mask=h_mask, other=0.0).to(
                tl.float32
            )
            cos2 = tl.load(
                cos_ptr + sc_base + HALF_ROPE_DIM + h_offs, mask=h_mask, other=0.0
            ).to(tl.float32)

            for h in tl.range(0, Q_HEADS):
                h_in = input_ptr + in_base + h * HEAD_DIM
                h_out = q_ptr + q_out_base + h * HEAD_DIM
                x1 = tl.load(h_in + h_offs, mask=h_mask, other=0.0).to(tl.float32)
                x2 = tl.load(h_in + HALF_ROPE_DIM + h_offs, mask=h_mask, other=0.0).to(
                    tl.float32
                )
                if HAS_TAIL:
                    xt = tl.load(h_in + ROPE_DIM + t_offs, mask=t_mask, other=0.0).to(
                        tl.float32
                    )
                if NORMS:
                    sum_sq = tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)
                    if HAS_TAIL:
                        sum_sq = sum_sq + tl.sum(xt * xt, axis=0)
                    rstd = tl.rsqrt(sum_sq / HEAD_DIM + eps)
                    x1 = x1 * rstd * qw1
                    x2 = x2 * rstd * qw2
                    if BIAS:
                        x1 = x1 + qb1
                        x2 = x2 + qb2
                    if HAS_TAIL:
                        xt = xt * rstd * qwt
                        if BIAS:
                            xt = xt + qbt
                tl.store(h_out + h_offs, (x1 * cos1 - x2 * sin1).to(q_ty), mask=h_mask)
                tl.store(
                    h_out + HALF_ROPE_DIM + h_offs,
                    (x2 * cos2 + x1 * sin2).to(q_ty),
                    mask=h_mask,
                )
                if HAS_TAIL:
                    tl.store(h_out + ROPE_DIM + t_offs, xt.to(q_ty), mask=t_mask)

            for h in tl.range(0, KV_HEADS):
                h_in = input_ptr + in_base + q_hidden_size + h * HEAD_DIM
                h_out = k_ptr + kv_out_base + h * HEAD_DIM
                x1 = tl.load(h_in + h_offs, mask=h_mask, other=0.0).to(tl.float32)
                x2 = tl.load(h_in + HALF_ROPE_DIM + h_offs, mask=h_mask, other=0.0).to(
                    tl.float32
                )
                if HAS_TAIL:
                    xt = tl.load(h_in + ROPE_DIM + t_offs, mask=t_mask, other=0.0).to(
                        tl.float32
                    )
                if NORMS:
                    sum_sq = tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)
                    if HAS_TAIL:
                        sum_sq = sum_sq + tl.sum(xt * xt, axis=0)
                    rstd = tl.rsqrt(sum_sq / HEAD_DIM + eps)
                    x1 = x1 * rstd * kw1
                    x2 = x2 * rstd * kw2
                    if BIAS:
                        x1 = x1 + kb1
                        x2 = x2 + kb2
                    if HAS_TAIL:
                        xt = xt * rstd * kwt
                        if BIAS:
                            xt = xt + kbt
                tl.store(h_out + h_offs, (x1 * cos1 - x2 * sin1).to(k_ty), mask=h_mask)
                tl.store(
                    h_out + HALF_ROPE_DIM + h_offs,
                    (x2 * cos2 + x1 * sin2).to(k_ty),
                    mask=h_mask,
                )
                if HAS_TAIL:
                    tl.store(h_out + ROPE_DIM + t_offs, xt.to(k_ty), mask=t_mask)
        else:
            sin_p = tl.load(sin_ptr + sc_base + safe_half, mask=r_mask, other=0.0).to(
                tl.float32
            )
            cos_p = tl.load(cos_ptr + sc_base + safe_half, mask=r_mask, other=0.0).to(
                tl.float32
            )

            for h in tl.range(0, Q_HEADS):
                h_in = input_ptr + in_base + h * HEAD_DIM
                h_out = q_ptr + q_out_base + h * HEAD_DIM
                xr = tl.load(h_in + r_offs, mask=r_mask, other=0.0).to(tl.float32)
                xp = tl.load(h_in + safe_partner, mask=r_mask, other=0.0).to(tl.float32)
                if HAS_TAIL:
                    xt = tl.load(h_in + ROPE_DIM + t_offs, mask=t_mask, other=0.0).to(
                        tl.float32
                    )
                if NORMS:
                    sum_sq = tl.sum(xr * xr, axis=0)
                    if HAS_TAIL:
                        sum_sq = sum_sq + tl.sum(xt * xt, axis=0)
                    rstd = tl.rsqrt(sum_sq / HEAD_DIM + eps)
                    xr = xr * rstd * qwr
                    xp = xp * rstd * qwp
                    if BIAS:
                        xr = xr + qbr
                        xp = xp + qbp
                    if HAS_TAIL:
                        xt = xt * rstd * qwt
                        if BIAS:
                            xt = xt + qbt
                out_r = xr * cos_p + sign * xp * sin_p
                tl.store(h_out + r_offs, out_r.to(q_ty), mask=r_mask)
                if HAS_TAIL:
                    tl.store(h_out + ROPE_DIM + t_offs, xt.to(q_ty), mask=t_mask)

            for h in tl.range(0, KV_HEADS):
                h_in = input_ptr + in_base + q_hidden_size + h * HEAD_DIM
                h_out = k_ptr + kv_out_base + h * HEAD_DIM
                xr = tl.load(h_in + r_offs, mask=r_mask, other=0.0).to(tl.float32)
                xp = tl.load(h_in + safe_partner, mask=r_mask, other=0.0).to(tl.float32)
                if HAS_TAIL:
                    xt = tl.load(h_in + ROPE_DIM + t_offs, mask=t_mask, other=0.0).to(
                        tl.float32
                    )
                if NORMS:
                    sum_sq = tl.sum(xr * xr, axis=0)
                    if HAS_TAIL:
                        sum_sq = sum_sq + tl.sum(xt * xt, axis=0)
                    rstd = tl.rsqrt(sum_sq / HEAD_DIM + eps)
                    xr = xr * rstd * kwr
                    xp = xp * rstd * kwp
                    if BIAS:
                        xr = xr + kbr
                        xp = xp + kbp
                    if HAS_TAIL:
                        xt = xt * rstd * kwt
                        if BIAS:
                            xt = xt + kbt
                out_r = xr * cos_p + sign * xp * sin_p
                tl.store(h_out + r_offs, out_r.to(k_ty), mask=r_mask)
                if HAS_TAIL:
                    tl.store(h_out + ROPE_DIM + t_offs, xt.to(k_ty), mask=t_mask)

        for h in tl.range(0, KV_HEADS):
            v_in = input_ptr + in_base + q_hidden_size + kv_hidden_size + h * HEAD_DIM
            v_out = v_ptr + kv_out_base + h * HEAD_DIM
            v_vals = tl.load(v_in + d_offs, mask=d_mask, other=0.0)
            tl.store(v_out + d_offs, v_vals, mask=d_mask)


def split_qkv_rmsnorm_rope(
    input,
    sin,
    cos,
    q_hidden_size,
    kv_hidden_size,
    head_dim,
    eps=None,
    q_weight=None,
    k_weight=None,
    q_bias=None,
    k_bias=None,
    is_neox_style=True,
):
    validate_split_qkv(
        input,
        sin,
        cos,
        q_hidden_size,
        kv_hidden_size,
        head_dim,
        eps,
        q_weight,
        k_weight,
        q_bias,
        k_bias,
        is_neox_style,
    )
    assert input.device.type == "npu", "Triton requires NPU input"
    if input.shape[0] == 0:
        return tuple(
            input.new_empty((0, width))
            for width in (q_hidden_size, kv_hidden_size, kv_hidden_size)
        )
    _, num_vectorcore = get_device_properties()
    max_cores = max(1, min(num_vectorcore, _MAX_GRID_DIM))

    batch_size = input.shape[0]
    total_hidden_size = q_hidden_size + kv_hidden_size * 2
    q_output = torch.empty(
        batch_size, q_hidden_size, device=input.device, dtype=input.dtype
    )
    k_output = torch.empty(
        batch_size, kv_hidden_size, device=input.device, dtype=input.dtype
    )
    v_output = torch.empty(
        batch_size, kv_hidden_size, device=input.device, dtype=input.dtype
    )
    NORMS = eps is not None
    BIAS = NORMS and (q_bias is not None)
    eps_f = float(eps) if NORMS else 0.0
    rope_dim = sin.shape[-1]

    if _needs_small_head_fallback(
        head_dim,
        rope_dim,
        input.element_size(),
        sin.element_size(),
        cos.element_size(),
        q_weight.element_size() if NORMS else None,
        k_weight.element_size() if NORMS else None,
        q_bias.element_size() if BIAS else None,
        k_bias.element_size() if BIAS else None,
    ):
        half_rope = rope_dim // 2
        tail_dim = head_dim - rope_dim
        num_progs = min(batch_size, max_cores)
        _split_qkv_rmsnorm_rope_1d_fallback_kernel[(num_progs,)](
            input,
            sin,
            cos,
            q_output,
            k_output,
            v_output,
            q_weight,
            q_bias,
            k_weight,
            k_bias,
            batch_size,
            eps_f,
            q_hidden_size,
            kv_hidden_size,
            total_hidden_size,
            q_hidden_size // head_dim,
            kv_hidden_size // head_dim,
            BIAS,
            NORMS,
            head_dim,
            rope_dim,
            half_rope,
            DO_HALF=is_neox_style,
            HAS_TAIL=tail_dim > 0,
            D_BLOCK=max(16, triton.next_power_of_2(head_dim)),
            ROPE_BLOCK=max(16, triton.next_power_of_2(rope_dim + 1)),
            HALF_BLOCK=max(16, triton.next_power_of_2(half_rope)),
            TAIL_BLOCK=(
                max(16, triton.next_power_of_2(tail_dim)) if tail_dim > 0 else 16
            ),
            multibuffer=(batch_size > num_progs),
        )
        return q_output, k_output, v_output

    max_q_elems, max_qk_elems = _select_ub_budget_nongated(
        input.dtype, head_dim, rope_dim, is_neox_style
    )
    block_m = (
        _choose_block_m(
            batch_size,
            q_hidden_size,
            kv_hidden_size,
            max_cores,
            max_q_elems,
            max_qk_elems,
        )
        if is_neox_style
        else 1
    )

    if block_m > 1:
        num_blocks = triton.cdiv(batch_size, block_m)
        num_progs = min(num_blocks, max_cores)
        _split_qkv_rmsnorm_rope_multirow_kernel[(num_progs,)](
            input,
            sin,
            cos,
            q_output,
            k_output,
            v_output,
            q_weight,
            q_bias,
            k_weight,
            k_bias,
            batch_size,
            num_blocks,
            eps_f,
            q_hidden_size,
            kv_hidden_size,
            total_hidden_size,
            q_hidden_size // head_dim,
            kv_hidden_size // head_dim,
            BIAS,
            NORMS,
            head_dim,
            rope_dim,
            rope_dim // 2,
            block_m,
            multibuffer=(num_blocks > num_progs),
        )
    else:
        n_cols = _choose_n_cols(
            batch_size,
            q_hidden_size,
            kv_hidden_size,
            head_dim,
            max_cores,
            max_q_elems,
            max_qk_elems,
        )
        n_rows = min(batch_size, max(1, max_cores // n_cols))
        Q_BLOCK_SIZE = q_hidden_size // n_cols
        KV_BLOCK_SIZE = kv_hidden_size // n_cols
        fits_ub = (Q_BLOCK_SIZE <= max_q_elems) and (
            Q_BLOCK_SIZE + KV_BLOCK_SIZE <= max_qk_elems
        )
        split_qkv_rmsnorm_rope_kernel[(n_rows, n_cols, 1)](
            input,
            sin,
            cos,
            q_output,
            k_output,
            v_output,
            q_weight,
            q_bias,
            k_weight,
            k_bias,
            batch_size,
            eps_f,
            q_hidden_size,
            kv_hidden_size,
            total_hidden_size,
            Q_BLOCK_SIZE,
            KV_BLOCK_SIZE,
            Q_BLOCK_SIZE // head_dim,
            KV_BLOCK_SIZE // head_dim,
            BIAS,
            NORMS,
            head_dim,
            rope_dim,
            rope_dim // 2,
            DO_HALF=is_neox_style,
            multibuffer=(batch_size > n_rows) and fits_ub,
        )

    return q_output, k_output, v_output


@triton.jit(do_not_specialize=["batch_size", "eps"])
def split_qkvgate_gemma_rmsnorm_rope_kernel(
    input_ptr,
    sin_ptr,
    cos_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    gate_ptr,
    q_weight_ptr,
    k_weight_ptr,
    batch_size,
    eps,
    q_hidden_size: tl.constexpr,
    kv_hidden_size: tl.constexpr,
    total_hidden_size: tl.constexpr,
    Q_BLOCK_SIZE: tl.constexpr,
    Q_GATE_BLOCK_SIZE: tl.constexpr,
    KV_BLOCK_SIZE: tl.constexpr,
    Q_HEADS_BLK: tl.constexpr,
    KV_HEADS_BLK: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    HALF_ROPE_DIM: tl.constexpr,
):
    """Single-pass persistent Q+gate+K+V split with native-dtype gate store."""
    row_pid = tl.program_id(0)
    col_pid = tl.program_id(1)
    row_step = tl.num_programs(0)

    d_offs = tl.arange(0, HEAD_DIM)
    q_w = tl.load(q_weight_ptr + d_offs).to(tl.float32) + 1.0
    k_w = tl.load(k_weight_ptr + d_offs).to(tl.float32) + 1.0

    qg_col = tl.cast(col_pid, tl.int64) * Q_GATE_BLOCK_SIZE + tl.arange(
        0, Q_GATE_BLOCK_SIZE
    )
    q_col = tl.cast(col_pid, tl.int64) * Q_BLOCK_SIZE + tl.arange(0, Q_BLOCK_SIZE)
    kv_col = tl.cast(col_pid, tl.int64) * KV_BLOCK_SIZE + tl.arange(0, KV_BLOCK_SIZE)
    half_offs = tl.arange(0, HALF_ROPE_DIM)

    q_ty = q_ptr.dtype.element_ty
    k_ty = k_ptr.dtype.element_ty

    for row_idx in tl.range(row_pid, batch_size, row_step):
        row_i64 = tl.cast(row_idx, tl.int64)
        in_base = row_i64 * total_hidden_size
        sc_base = row_i64 * ROPE_DIM

        # Load sin/cos once per token and share across Q and K.
        sin1 = (
            tl.load(sin_ptr + sc_base + half_offs)
            .to(tl.float32)
            .reshape(1, HALF_ROPE_DIM)
        )
        sin2 = (
            tl.load(sin_ptr + sc_base + HALF_ROPE_DIM + half_offs)
            .to(tl.float32)
            .reshape(1, HALF_ROPE_DIM)
        )
        cos1 = (
            tl.load(cos_ptr + sc_base + half_offs)
            .to(tl.float32)
            .reshape(1, HALF_ROPE_DIM)
        )
        cos2 = (
            tl.load(cos_ptr + sc_base + HALF_ROPE_DIM + half_offs)
            .to(tl.float32)
            .reshape(1, HALF_ROPE_DIM)
        )

        # Q & Gate: deinterleave in native dtype and write gate immediately.
        qg_raw = tl.load(input_ptr + in_base + qg_col).reshape(
            Q_HEADS_BLK, HEAD_DIM * 2
        )
        gate_raw = al.extract_slice(
            qg_raw,
            offsets=(0, HEAD_DIM),
            sizes=(Q_HEADS_BLK, HEAD_DIM),
            strides=(1, 1),
        )
        q_out_base = row_i64 * q_hidden_size
        tl.store(gate_ptr + q_out_base + q_col, gate_raw.reshape(Q_BLOCK_SIZE))

        q_vals = al.extract_slice(
            qg_raw, offsets=(0, 0), sizes=(Q_HEADS_BLK, HEAD_DIM), strides=(1, 1)
        ).to(tl.float32)
        q_var = tl.sum(q_vals * q_vals, axis=1) / HEAD_DIM
        q_rstd = tl.rsqrt(q_var + eps).reshape(Q_HEADS_BLK, 1)
        q_vals = q_vals * q_rstd * q_w[None, :]

        qx1 = al.extract_slice(
            q_vals, offsets=(0, 0), sizes=(Q_HEADS_BLK, HALF_ROPE_DIM), strides=(1, 1)
        )
        qx2 = al.extract_slice(
            q_vals,
            offsets=(0, HALF_ROPE_DIM),
            sizes=(Q_HEADS_BLK, HALF_ROPE_DIM),
            strides=(1, 1),
        )
        qo1 = qx1 * cos1 - qx2 * sin1
        qo2 = qx2 * cos2 + qx1 * sin2
        q_vals = al.insert_slice(
            q_vals,
            qo1,
            offsets=(0, 0),
            sizes=(Q_HEADS_BLK, HALF_ROPE_DIM),
            strides=(1, 1),
        )
        q_vals = al.insert_slice(
            q_vals,
            qo2,
            offsets=(0, HALF_ROPE_DIM),
            sizes=(Q_HEADS_BLK, HALF_ROPE_DIM),
            strides=(1, 1),
        )
        tl.store(q_ptr + q_out_base + q_col, q_vals.reshape(Q_BLOCK_SIZE).to(q_ty))

        # K
        k_vals = (
            tl.load(input_ptr + in_base + q_hidden_size * 2 + kv_col)
            .to(tl.float32)
            .reshape(KV_HEADS_BLK, HEAD_DIM)
        )
        k_var = tl.sum(k_vals * k_vals, axis=1) / HEAD_DIM
        k_rstd = tl.rsqrt(k_var + eps).reshape(KV_HEADS_BLK, 1)
        k_vals = k_vals * k_rstd * k_w[None, :]
        kx1 = al.extract_slice(
            k_vals, offsets=(0, 0), sizes=(KV_HEADS_BLK, HALF_ROPE_DIM), strides=(1, 1)
        )
        kx2 = al.extract_slice(
            k_vals,
            offsets=(0, HALF_ROPE_DIM),
            sizes=(KV_HEADS_BLK, HALF_ROPE_DIM),
            strides=(1, 1),
        )
        ko1 = kx1 * cos1 - kx2 * sin1
        ko2 = kx2 * cos2 + kx1 * sin2
        k_vals = al.insert_slice(
            k_vals,
            ko1,
            offsets=(0, 0),
            sizes=(KV_HEADS_BLK, HALF_ROPE_DIM),
            strides=(1, 1),
        )
        k_vals = al.insert_slice(
            k_vals,
            ko2,
            offsets=(0, HALF_ROPE_DIM),
            sizes=(KV_HEADS_BLK, HALF_ROPE_DIM),
            strides=(1, 1),
        )
        kv_out_base = row_i64 * kv_hidden_size
        tl.store(k_ptr + kv_out_base + kv_col, k_vals.reshape(KV_BLOCK_SIZE).to(k_ty))

        # V (native dtype copy)
        v_vals = tl.load(
            input_ptr + in_base + q_hidden_size * 2 + kv_hidden_size + kv_col
        )
        tl.store(v_ptr + kv_out_base + kv_col, v_vals)


@triton.jit(do_not_specialize=["batch_size", "num_blocks", "eps"])
def _split_qkvgate_gemma_rmsnorm_rope_multirow_kernel(
    input_ptr,
    sin_ptr,
    cos_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    gate_ptr,
    q_weight_ptr,
    k_weight_ptr,
    batch_size,
    num_blocks,
    eps,
    q_hidden_size: tl.constexpr,
    qgate_hidden_size: tl.constexpr,
    kv_hidden_size: tl.constexpr,
    total_hidden_size: tl.constexpr,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    HALF_ROPE_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """Multi-row persistent Q+gate+K+V kernel for narrow TP widths."""
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    d_offs = tl.arange(0, HEAD_DIM)
    q_w = tl.load(q_weight_ptr + d_offs).to(tl.float32) + 1.0
    k_w = tl.load(k_weight_ptr + d_offs).to(tl.float32) + 1.0

    m_local = tl.arange(0, BLOCK_M)
    qg_offs = tl.arange(0, qgate_hidden_size)
    q_offs = tl.arange(0, q_hidden_size)
    kv_offs = tl.arange(0, kv_hidden_size)
    half_offs = tl.arange(0, HALF_ROPE_DIM)
    q_ty = q_ptr.dtype.element_ty
    k_ty = k_ptr.dtype.element_ty

    for blk in tl.range(pid, num_blocks, num_progs):
        row_ids = tl.cast(blk, tl.int64) * BLOCK_M + m_local.to(tl.int64)
        row_mask = row_ids < batch_size
        mask_2d = row_mask[:, None]
        in_base = row_ids[:, None] * total_hidden_size
        sc_base = row_ids[:, None] * ROPE_DIM

        sin1 = (
            tl.load(sin_ptr + sc_base + half_offs[None, :], mask=mask_2d, other=0.0)
            .to(tl.float32)
            .reshape(BLOCK_M, 1, HALF_ROPE_DIM)
        )
        sin2 = (
            tl.load(
                sin_ptr + sc_base + HALF_ROPE_DIM + half_offs[None, :],
                mask=mask_2d,
                other=0.0,
            )
            .to(tl.float32)
            .reshape(BLOCK_M, 1, HALF_ROPE_DIM)
        )
        cos1 = (
            tl.load(cos_ptr + sc_base + half_offs[None, :], mask=mask_2d, other=0.0)
            .to(tl.float32)
            .reshape(BLOCK_M, 1, HALF_ROPE_DIM)
        )
        cos2 = (
            tl.load(
                cos_ptr + sc_base + HALF_ROPE_DIM + half_offs[None, :],
                mask=mask_2d,
                other=0.0,
            )
            .to(tl.float32)
            .reshape(BLOCK_M, 1, HALF_ROPE_DIM)
        )

        # Q & Gate: native-dtype deinterleave and immediate gate store.
        qg_raw = tl.load(
            input_ptr + in_base + qg_offs[None, :], mask=mask_2d, other=0.0
        ).reshape(BLOCK_M, Q_HEADS, HEAD_DIM * 2)
        gate_raw = al.extract_slice(
            qg_raw,
            offsets=(0, 0, HEAD_DIM),
            sizes=(BLOCK_M, Q_HEADS, HEAD_DIM),
            strides=(1, 1, 1),
        )
        q_out_base = row_ids[:, None] * q_hidden_size
        tl.store(
            gate_ptr + q_out_base + q_offs[None, :],
            gate_raw.reshape(BLOCK_M, q_hidden_size),
            mask=mask_2d,
        )

        q_vals = al.extract_slice(
            qg_raw,
            offsets=(0, 0, 0),
            sizes=(BLOCK_M, Q_HEADS, HEAD_DIM),
            strides=(1, 1, 1),
        ).to(tl.float32)
        q_var = tl.sum(q_vals * q_vals, axis=2) / HEAD_DIM
        q_rstd = tl.rsqrt(q_var + eps).reshape(BLOCK_M, Q_HEADS, 1)
        q_vals = q_vals * q_rstd * q_w[None, None, :]

        qx1 = al.extract_slice(
            q_vals,
            offsets=(0, 0, 0),
            sizes=(BLOCK_M, Q_HEADS, HALF_ROPE_DIM),
            strides=(1, 1, 1),
        )
        qx2 = al.extract_slice(
            q_vals,
            offsets=(0, 0, HALF_ROPE_DIM),
            sizes=(BLOCK_M, Q_HEADS, HALF_ROPE_DIM),
            strides=(1, 1, 1),
        )
        qo1 = qx1 * cos1 - qx2 * sin1
        qo2 = qx2 * cos2 + qx1 * sin2
        q_vals = al.insert_slice(
            q_vals,
            qo1,
            offsets=(0, 0, 0),
            sizes=(BLOCK_M, Q_HEADS, HALF_ROPE_DIM),
            strides=(1, 1, 1),
        )
        q_vals = al.insert_slice(
            q_vals,
            qo2,
            offsets=(0, 0, HALF_ROPE_DIM),
            sizes=(BLOCK_M, Q_HEADS, HALF_ROPE_DIM),
            strides=(1, 1, 1),
        )
        tl.store(
            q_ptr + q_out_base + q_offs[None, :],
            q_vals.reshape(BLOCK_M, q_hidden_size).to(q_ty),
            mask=mask_2d,
        )

        # K
        k_vals = (
            tl.load(
                input_ptr + in_base + qgate_hidden_size + kv_offs[None, :],
                mask=mask_2d,
                other=0.0,
            )
            .to(tl.float32)
            .reshape(BLOCK_M, KV_HEADS, HEAD_DIM)
        )
        k_var = tl.sum(k_vals * k_vals, axis=2) / HEAD_DIM
        k_rstd = tl.rsqrt(k_var + eps).reshape(BLOCK_M, KV_HEADS, 1)
        k_vals = k_vals * k_rstd * k_w[None, None, :]

        kx1 = al.extract_slice(
            k_vals,
            offsets=(0, 0, 0),
            sizes=(BLOCK_M, KV_HEADS, HALF_ROPE_DIM),
            strides=(1, 1, 1),
        )
        kx2 = al.extract_slice(
            k_vals,
            offsets=(0, 0, HALF_ROPE_DIM),
            sizes=(BLOCK_M, KV_HEADS, HALF_ROPE_DIM),
            strides=(1, 1, 1),
        )
        ko1 = kx1 * cos1 - kx2 * sin1
        ko2 = kx2 * cos2 + kx1 * sin2
        k_vals = al.insert_slice(
            k_vals,
            ko1,
            offsets=(0, 0, 0),
            sizes=(BLOCK_M, KV_HEADS, HALF_ROPE_DIM),
            strides=(1, 1, 1),
        )
        k_vals = al.insert_slice(
            k_vals,
            ko2,
            offsets=(0, 0, HALF_ROPE_DIM),
            sizes=(BLOCK_M, KV_HEADS, HALF_ROPE_DIM),
            strides=(1, 1, 1),
        )
        kv_out_base = row_ids[:, None] * kv_hidden_size
        tl.store(
            k_ptr + kv_out_base + kv_offs[None, :],
            k_vals.reshape(BLOCK_M, kv_hidden_size).to(k_ty),
            mask=mask_2d,
        )

        # V (native dtype copy)
        v_vals = tl.load(
            input_ptr + in_base + qgate_hidden_size + kv_hidden_size + kv_offs[None, :],
            mask=mask_2d,
            other=0.0,
        )
        tl.store(v_ptr + kv_out_base + kv_offs[None, :], v_vals, mask=mask_2d)


@triton.jit(do_not_specialize=["batch_size", "eps"])
def _split_qkvgate_gemma_rmsnorm_rope_1d_fallback_kernel(
    input_ptr,
    sin_ptr,
    cos_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    gate_ptr,
    q_weight_ptr,
    k_weight_ptr,
    batch_size,
    eps,
    q_hidden_size: tl.constexpr,
    qgate_hidden_size: tl.constexpr,
    kv_hidden_size: tl.constexpr,
    total_hidden_size: tl.constexpr,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    HALF_ROPE_DIM: tl.constexpr,
    HAS_TAIL: tl.constexpr,
    D_BLOCK: tl.constexpr,
    HALF_BLOCK: tl.constexpr,
    TAIL_BLOCK: tl.constexpr,
):
    """1D unit-stride per-head fallback for sub-32B gated head/rope edge shapes."""
    row_pid = tl.program_id(0)
    row_step = tl.num_programs(0)

    tail_dim: tl.constexpr = HEAD_DIM - ROPE_DIM
    d_offs = tl.arange(0, D_BLOCK)
    d_mask = d_offs < HEAD_DIM
    h_offs = tl.arange(0, HALF_BLOCK)
    h_mask = h_offs < HALF_ROPE_DIM
    t_offs = tl.arange(0, TAIL_BLOCK)
    t_mask = t_offs < tail_dim

    qw1 = tl.load(q_weight_ptr + h_offs, mask=h_mask, other=0.0).to(tl.float32) + 1.0
    qw2 = (
        tl.load(q_weight_ptr + HALF_ROPE_DIM + h_offs, mask=h_mask, other=0.0).to(
            tl.float32
        )
        + 1.0
    )
    kw1 = tl.load(k_weight_ptr + h_offs, mask=h_mask, other=0.0).to(tl.float32) + 1.0
    kw2 = (
        tl.load(k_weight_ptr + HALF_ROPE_DIM + h_offs, mask=h_mask, other=0.0).to(
            tl.float32
        )
        + 1.0
    )
    if HAS_TAIL:
        qwt = (
            tl.load(q_weight_ptr + ROPE_DIM + t_offs, mask=t_mask, other=0.0).to(
                tl.float32
            )
            + 1.0
        )
        kwt = (
            tl.load(k_weight_ptr + ROPE_DIM + t_offs, mask=t_mask, other=0.0).to(
                tl.float32
            )
            + 1.0
        )

    q_ty = q_ptr.dtype.element_ty
    k_ty = k_ptr.dtype.element_ty

    for row_idx in tl.range(row_pid, batch_size, row_step):
        row_i64 = tl.cast(row_idx, tl.int64)
        in_base = row_i64 * total_hidden_size
        sc_base = row_i64 * ROPE_DIM
        q_out_base = row_i64 * q_hidden_size
        kv_out_base = row_i64 * kv_hidden_size

        sin1 = tl.load(sin_ptr + sc_base + h_offs, mask=h_mask, other=0.0).to(
            tl.float32
        )
        sin2 = tl.load(
            sin_ptr + sc_base + HALF_ROPE_DIM + h_offs, mask=h_mask, other=0.0
        ).to(tl.float32)
        cos1 = tl.load(cos_ptr + sc_base + h_offs, mask=h_mask, other=0.0).to(
            tl.float32
        )
        cos2 = tl.load(
            cos_ptr + sc_base + HALF_ROPE_DIM + h_offs, mask=h_mask, other=0.0
        ).to(tl.float32)

        for h in tl.range(0, Q_HEADS):
            h_in = input_ptr + in_base + h * (HEAD_DIM * 2)
            h_out = q_ptr + q_out_base + h * HEAD_DIM
            g_out = gate_ptr + q_out_base + h * HEAD_DIM

            gate_vals = tl.load(h_in + HEAD_DIM + d_offs, mask=d_mask, other=0.0)
            tl.store(g_out + d_offs, gate_vals, mask=d_mask)

            x1 = tl.load(h_in + h_offs, mask=h_mask, other=0.0).to(tl.float32)
            x2 = tl.load(h_in + HALF_ROPE_DIM + h_offs, mask=h_mask, other=0.0).to(
                tl.float32
            )
            if HAS_TAIL:
                xt = tl.load(h_in + ROPE_DIM + t_offs, mask=t_mask, other=0.0).to(
                    tl.float32
                )
            sum_sq = tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)
            if HAS_TAIL:
                sum_sq = sum_sq + tl.sum(xt * xt, axis=0)
            rstd = tl.rsqrt(sum_sq / HEAD_DIM + eps)
            x1 = x1 * rstd * qw1
            x2 = x2 * rstd * qw2
            tl.store(h_out + h_offs, (x1 * cos1 - x2 * sin1).to(q_ty), mask=h_mask)
            tl.store(
                h_out + HALF_ROPE_DIM + h_offs,
                (x2 * cos2 + x1 * sin2).to(q_ty),
                mask=h_mask,
            )
            if HAS_TAIL:
                tl.store(
                    h_out + ROPE_DIM + t_offs, (xt * rstd * qwt).to(q_ty), mask=t_mask
                )

        for h in tl.range(0, KV_HEADS):
            k_in = input_ptr + in_base + qgate_hidden_size + h * HEAD_DIM
            k_out = k_ptr + kv_out_base + h * HEAD_DIM
            x1 = tl.load(k_in + h_offs, mask=h_mask, other=0.0).to(tl.float32)
            x2 = tl.load(k_in + HALF_ROPE_DIM + h_offs, mask=h_mask, other=0.0).to(
                tl.float32
            )
            if HAS_TAIL:
                xt = tl.load(k_in + ROPE_DIM + t_offs, mask=t_mask, other=0.0).to(
                    tl.float32
                )
            sum_sq = tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)
            if HAS_TAIL:
                sum_sq = sum_sq + tl.sum(xt * xt, axis=0)
            rstd = tl.rsqrt(sum_sq / HEAD_DIM + eps)
            x1 = x1 * rstd * kw1
            x2 = x2 * rstd * kw2
            tl.store(k_out + h_offs, (x1 * cos1 - x2 * sin1).to(k_ty), mask=h_mask)
            tl.store(
                k_out + HALF_ROPE_DIM + h_offs,
                (x2 * cos2 + x1 * sin2).to(k_ty),
                mask=h_mask,
            )
            if HAS_TAIL:
                tl.store(
                    k_out + ROPE_DIM + t_offs, (xt * rstd * kwt).to(k_ty), mask=t_mask
                )

            v_in = (
                input_ptr + in_base + qgate_hidden_size + kv_hidden_size + h * HEAD_DIM
            )
            v_out = v_ptr + kv_out_base + h * HEAD_DIM
            v_vals = tl.load(v_in + d_offs, mask=d_mask, other=0.0)
            tl.store(v_out + d_offs, v_vals, mask=d_mask)


def split_qkvgate_gemma_rmsnorm_rope(
    input,
    sin,
    cos,
    q_hidden_size,
    kv_hidden_size,
    head_dim,
    rope_dim,
    eps,
    q_weight,
    k_weight,
):
    validate_split_qkvgate(
        input,
        sin,
        cos,
        q_hidden_size,
        kv_hidden_size,
        head_dim,
        rope_dim,
        eps,
        q_weight,
        k_weight,
    )
    assert input.device.type == "npu", "Triton requires NPU input"
    if input.shape[0] == 0:
        return tuple(
            input.new_empty((0, width))
            for width in (q_hidden_size, kv_hidden_size, kv_hidden_size, q_hidden_size)
        )
    _, num_vectorcore = get_device_properties()
    max_cores = max(1, min(num_vectorcore, _MAX_GRID_DIM))

    batch_size = input.shape[0]
    qgate_hidden_size = q_hidden_size * 2
    total_hidden_size = qgate_hidden_size + kv_hidden_size * 2
    q_output = torch.empty(
        batch_size, q_hidden_size, device=input.device, dtype=input.dtype
    )
    k_output = torch.empty(
        batch_size, kv_hidden_size, device=input.device, dtype=input.dtype
    )
    v_output = torch.empty(
        batch_size, kv_hidden_size, device=input.device, dtype=input.dtype
    )
    gate_output = torch.empty(
        batch_size, q_hidden_size, device=input.device, dtype=input.dtype
    )
    eps_f = float(eps)

    if _needs_small_head_fallback(
        head_dim,
        rope_dim,
        input.element_size(),
        sin.element_size(),
        cos.element_size(),
        q_weight.element_size(),
        k_weight.element_size(),
    ):
        half_rope = rope_dim // 2
        tail_dim = head_dim - rope_dim
        num_progs = min(batch_size, max_cores)
        _split_qkvgate_gemma_rmsnorm_rope_1d_fallback_kernel[(num_progs,)](
            input,
            sin,
            cos,
            q_output,
            k_output,
            v_output,
            gate_output,
            q_weight,
            k_weight,
            batch_size,
            eps_f,
            q_hidden_size,
            qgate_hidden_size,
            kv_hidden_size,
            total_hidden_size,
            q_hidden_size // head_dim,
            kv_hidden_size // head_dim,
            head_dim,
            rope_dim,
            half_rope,
            HAS_TAIL=tail_dim > 0,
            D_BLOCK=max(16, triton.next_power_of_2(head_dim)),
            HALF_BLOCK=max(16, triton.next_power_of_2(half_rope)),
            TAIL_BLOCK=(
                max(16, triton.next_power_of_2(tail_dim)) if tail_dim > 0 else 16
            ),
            multibuffer=(batch_size > num_progs),
        )
        return q_output, k_output, v_output, gate_output

    max_mr_q, max_mr_qk = _select_ub_budget_gated(
        input.dtype, q_hidden_size, kv_hidden_size, head_dim, rope_dim, multirow=True
    )
    block_m = _choose_block_m(
        batch_size, q_hidden_size, kv_hidden_size, max_cores, max_mr_q, max_mr_qk
    )

    if block_m > 1:
        num_blocks = triton.cdiv(batch_size, block_m)
        num_progs = min(num_blocks, max_cores)
        _split_qkvgate_gemma_rmsnorm_rope_multirow_kernel[(num_progs,)](
            input,
            sin,
            cos,
            q_output,
            k_output,
            v_output,
            gate_output,
            q_weight,
            k_weight,
            batch_size,
            num_blocks,
            eps_f,
            q_hidden_size,
            qgate_hidden_size,
            kv_hidden_size,
            total_hidden_size,
            q_hidden_size // head_dim,
            kv_hidden_size // head_dim,
            head_dim,
            rope_dim,
            rope_dim // 2,
            block_m,
            multibuffer=(num_blocks > num_progs),
        )
    else:
        max_q_elems, max_qk_elems = _select_ub_budget_gated(
            input.dtype,
            q_hidden_size,
            kv_hidden_size,
            head_dim,
            rope_dim,
            multirow=False,
        )
        n_cols = _choose_n_cols(
            batch_size,
            q_hidden_size,
            kv_hidden_size,
            head_dim,
            max_cores,
            max_q_elems,
            max_qk_elems,
        )
        n_rows = min(batch_size, max(1, max_cores // n_cols))
        Q_BLOCK_SIZE = q_hidden_size // n_cols
        KV_BLOCK_SIZE = kv_hidden_size // n_cols
        fits_ub = (Q_BLOCK_SIZE <= max_q_elems) and (
            Q_BLOCK_SIZE + KV_BLOCK_SIZE <= max_qk_elems
        )
        split_qkvgate_gemma_rmsnorm_rope_kernel[(n_rows, n_cols, 1)](
            input,
            sin,
            cos,
            q_output,
            k_output,
            v_output,
            gate_output,
            q_weight,
            k_weight,
            batch_size,
            eps_f,
            q_hidden_size,
            kv_hidden_size,
            total_hidden_size,
            Q_BLOCK_SIZE,
            Q_BLOCK_SIZE * 2,
            KV_BLOCK_SIZE,
            Q_BLOCK_SIZE // head_dim,
            KV_BLOCK_SIZE // head_dim,
            head_dim,
            rope_dim,
            rope_dim // 2,
            multibuffer=(batch_size > n_rows) and fits_ub,
        )

    return q_output, k_output, v_output, gate_output
