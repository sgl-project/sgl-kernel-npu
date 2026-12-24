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
