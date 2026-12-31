"""Triton-Ascend mHC pre-mix, Sinkhorn normalization and fused input RMSNorm."""

import torch
import triton
import triton.language as tl

from .common import bounded_tile

# FP32 element budget for each live projection tile in the fallback path.
_PROJ_TILE_ELEMENTS = 16384
# FP32 element budget for each live [N_PAD, BLOCK_K] padded-row projection tile
# in the fused path. One padded row at a time keeps the 64-bit row offsets and
# FP32 tile within the same UB footprint as the original 8-row chunk.
_PROJ_ROW_TILE_ELEMENTS = 8192
# Maximum padded projection row count (`m_pad`) handled by the single-block
# fused path. `m_pad` can reach 8192 for hc_mult=64; above this bound the tiled
# fallback splits rows across the grid's second dimension with M_BLOCK <= 512.
_MAX_PROJ_M_BLOCK = 512
# FP32 element budget for each live 2D residual tile (N_PAD x BLOCK_D) in the
# layer-input pass. With BLOCK_D up to 4096 a D <= 4096 layer input stays in a
# single tile and keeps its BF16-rounded sum in registers.
_LAYER_TILE_ELEMENTS = 16384
# Preferred tile ceilings before the element budget is applied. Both caps are
# powers of two because tl.arange requires power-of-two extents.
_PREFERRED_BLOCK_K = 2048
_PREFERRED_BLOCK_D = 4096
# Smallest preferred tile before the hard element budget is enforced.
_PREFERRED_TILE_FLOOR = 16


@triton.jit
def _mhc_pre_sinkhorn(
    cm,
    comb_mask,
    hc_sinkhorn_eps,
    SINKHORN_REPEAT: tl.constexpr,
):
    """Softmax plus alternating row/column Sinkhorn normalization on a 2D tile.

    Wrapper validation guarantees ``SINKHORN_REPEAT >= 1``. Uses ``-1e30``
    instead of ``-inf`` as the masked-out softmax floor to avoid BiShengIR
    non-finite reduction quirks on padded Sinkhorn lanes.
    """
    row_max = tl.max(tl.where(comb_mask, cm, -1e30), axis=1)
    ex = tl.where(comb_mask, tl.exp(cm - row_max[:, None]), 0.0)
    row_sum = tl.sum(ex, axis=1)
    cm = tl.where(comb_mask, ex / row_sum[:, None] + hc_sinkhorn_eps, 0.0)
    col_sum = tl.sum(cm, axis=0)
    cm = tl.where(comb_mask, cm / (col_sum[None, :] + hc_sinkhorn_eps), 0.0)
    for _ in range(SINKHORN_REPEAT - 1):
        row_sum = tl.sum(cm, axis=1)
        cm = tl.where(comb_mask, cm / (row_sum[:, None] + hc_sinkhorn_eps), 0.0)
        col_sum = tl.sum(cm, axis=0)
        cm = tl.where(comb_mask, cm / (col_sum[None, :] + hc_sinkhorn_eps), 0.0)
    return cm


@triton.jit
def _mhc_pre_gates_and_comb_mat(
    pre_raw,
    post_raw,
    comb_raw,
    scale_ptr,
    base_ptr,
    post_ptr,
    comb_ptr,
    token_id,
    hc_pre_eps,
    hc_sinkhorn_eps,
    hc_post_mult_value,
    N: tl.constexpr,
    N_PAD: tl.constexpr,
    SINKHORN_REPEAT: tl.constexpr,
):
    """Compute pre/post gates and Sinkhorn comb from register accumulators."""
    col_idx = tl.arange(0, N_PAD)
    n_mask = col_idx < N
    scale0 = tl.load(scale_ptr)
    scale1 = tl.load(scale_ptr + 1)
    scale2 = tl.load(scale_ptr + 2)
    base_pre = tl.load(base_ptr + col_idx, mask=n_mask, other=0.0)
    base_post = tl.load(base_ptr + N + col_idx, mask=n_mask, other=0.0)
    pre = tl.sigmoid(pre_raw * scale0 + base_pre) + hc_pre_eps
    pre = tl.where(n_mask, pre, 0.0)
    post = hc_post_mult_value * tl.sigmoid(post_raw * scale1 + base_post)
    post = tl.where(n_mask, post, 0.0)
    token = token_id.to(tl.int64)
    tl.store(post_ptr + token * N + col_idx, post, mask=n_mask)

    comb_mask = n_mask[:, None] & n_mask[None, :]
    off = col_idx[:, None] * N + col_idx[None, :]
    base_comb = tl.load(base_ptr + 2 * N + off, mask=comb_mask, other=0.0)
    cm = comb_raw * scale2 + base_comb
    cm = _mhc_pre_sinkhorn(cm, comb_mask, hc_sinkhorn_eps, SINKHORN_REPEAT)
    tl.store(comb_ptr + token * (N * N) + off, cm, mask=comb_mask)
    return pre


@triton.jit
def _mhc_pre_gates_and_comb_ptr(
    mix_ptr,
    token_id,
    scale_ptr,
    base_ptr,
    post_ptr,
    comb_ptr,
    hc_pre_eps,
    hc_sinkhorn_eps,
    hc_post_mult_value,
    N: tl.constexpr,
    N_PAD: tl.constexpr,
    M_PAD: tl.constexpr,
    SINKHORN_REPEAT: tl.constexpr,
):
    """Compute gates and Sinkhorn comb from a stored mix row (fallback path)."""
    token = token_id.to(tl.int64)
    mix_row = mix_ptr + token * M_PAD
    j = tl.arange(0, N_PAD)
    j_mask = j < N
    pre_raw = tl.load(mix_row + j, mask=j_mask, other=0.0)
    post_raw = tl.load(mix_row + N + j, mask=j_mask, other=0.0)

    scale0 = tl.load(scale_ptr)
    scale1 = tl.load(scale_ptr + 1)
    scale2 = tl.load(scale_ptr + 2)
    base_pre = tl.load(base_ptr + j, mask=j_mask, other=0.0)
    base_post = tl.load(base_ptr + N + j, mask=j_mask, other=0.0)
    pre = tl.sigmoid(pre_raw * scale0 + base_pre) + hc_pre_eps
    pre = tl.where(j_mask, pre, 0.0)
    post = hc_post_mult_value * tl.sigmoid(post_raw * scale1 + base_post)
    post = tl.where(j_mask, post, 0.0)
    tl.store(post_ptr + token * N + j, post, mask=j_mask)

    comb_mask = j_mask[:, None] & j_mask[None, :]
    off = j[:, None] * N + j[None, :]
    comb_raw = tl.load(mix_row + 2 * N + off, mask=comb_mask, other=0.0)
    comb_base = tl.load(base_ptr + 2 * N + off, mask=comb_mask, other=0.0)
    cm = comb_raw * scale2 + comb_base
    cm = _mhc_pre_sinkhorn(cm, comb_mask, hc_sinkhorn_eps, SINKHORN_REPEAT)
    tl.store(comb_ptr + token * (N * N) + off, cm, mask=comb_mask)
    return pre


@triton.jit
def _mhc_pre_layer_input(
    pre_t,
    residual_ptr,
    norm_weight_ptr,
    out_ptr,
    tok_id,
    norm_eps,
    D: tl.constexpr,
    N: tl.constexpr,
    N_PAD: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_NORM: tl.constexpr,
):
    """Weighted stream sum with optional fused BF16-rounded RMSNorm."""
    m_idx = tl.arange(0, N_PAD)
    m_mask = m_idx < N
    x_row = residual_ptr + tok_id.to(tl.int64) * (N * D)
    out_row = out_ptr + tok_id.to(tl.int64) * D
    m_base = m_idx.to(tl.int64) * D
    if D <= BLOCK_D:
        # Single-tile path keeps the BF16-rounded stream sum in registers.
        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < D
        x_tile = tl.load(
            x_row + m_base[:, None] + d_offs[None, :],
            mask=m_mask[:, None] & d_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        li = tl.sum(pre_t[:, None] * x_tile, axis=0)
        li_bf16 = li.to(tl.bfloat16)
        if HAS_NORM:
            li_rounded = li_bf16.to(tl.float32)
            sumsq = tl.sum(tl.where(d_mask, li_rounded * li_rounded, 0.0), axis=0)
            inv_rms = tl.rsqrt(sumsq / D + norm_eps)
            weight = (
                tl.load(norm_weight_ptr + d_offs, mask=d_mask, other=0.0)
                .to(tl.bfloat16)
                .to(tl.float32)
            )
            y = li_rounded * inv_rms * weight
            tl.store(out_row + d_offs, y.to(tl.bfloat16), mask=d_mask)
        else:
            tl.store(out_row + d_offs, li_bf16, mask=d_mask)
    else:
        sumsq = tl.zeros((), dtype=tl.float32)
        for d_off in tl.range(0, D, BLOCK_D):
            d_offs = d_off + tl.arange(0, BLOCK_D)
            d_mask = d_offs < D
            x_tile = tl.load(
                x_row + m_base[:, None] + d_offs[None, :],
                mask=m_mask[:, None] & d_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            li = tl.sum(pre_t[:, None] * x_tile, axis=0)
            li_bf16 = li.to(tl.bfloat16)
            tl.store(out_row + d_offs, li_bf16, mask=d_mask)
            if HAS_NORM:
                li_rounded = li_bf16.to(tl.float32)
                sumsq += tl.sum(tl.where(d_mask, li_rounded * li_rounded, 0.0), axis=0)
        if HAS_NORM:
            inv_rms = tl.rsqrt(sumsq / D + norm_eps)
            for d_off in tl.range(0, D, BLOCK_D):
                d_offs = d_off + tl.arange(0, BLOCK_D)
                d_mask = d_offs < D
                li = tl.load(out_row + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                weight = (
                    tl.load(norm_weight_ptr + d_offs, mask=d_mask, other=0.0)
                    .to(tl.bfloat16)
                    .to(tl.float32)
                )
                y = li * inv_rms * weight
                tl.store(out_row + d_offs, y.to(tl.bfloat16), mask=d_mask)


@triton.jit(
    do_not_specialize=[
        "rms_eps",
        "hc_pre_eps",
        "hc_sinkhorn_eps",
        "hc_post_mult_value",
        "norm_eps",
    ]
)
def _mhc_pre_fused_kernel(
    residual_ptr,
    fn_ptr,
    scale_ptr,
    base_ptr,
    norm_weight_ptr,
    post_ptr,
    comb_ptr,
    out_ptr,
    rms_eps,
    hc_pre_eps,
    hc_sinkhorn_eps,
    hc_post_mult_value,
    norm_eps,
    K: tl.constexpr,
    D: tl.constexpr,
    N: tl.constexpr,
    N_PAD: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
    EPS_OUTSIDE_SQRT: tl.constexpr,
    HAS_NORM: tl.constexpr,
    SINKHORN_REPEAT: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    col_idx = tl.arange(0, N_PAD)
    col_mask = col_idx < N
    x_row = residual_ptr + tok * K
    if K == 1:
        # K == 1 implies N == 1, D == 1 (contiguous [3, 1] fn). Scalar path
        # avoids a BiShengIR consolidateToTail crash on [1, 1] masked subviews.
        x_val = tl.load(x_row).to(tl.float32)
        sumsq = x_val * x_val
        pre_val = tl.load(fn_ptr).to(tl.float32) * x_val
        post_val = tl.load(fn_ptr + 1).to(tl.float32) * x_val
        comb_val = tl.load(fn_ptr + 2).to(tl.float32) * x_val
        pre_acc = tl.where(col_mask, pre_val, 0.0)
        post_acc = tl.where(col_mask, post_val, 0.0)
        comb_acc = tl.where(col_mask[:, None] & col_mask[None, :], comb_val, 0.0)
    else:
        pre_acc = tl.zeros((N_PAD,), dtype=tl.float32)
        post_acc = tl.zeros((N_PAD,), dtype=tl.float32)
        comb_acc = tl.zeros((N_PAD, N_PAD), dtype=tl.float32)
        sumsq = tl.zeros((), dtype=tl.float32)
        # Padded columns reuse the last valid column; their results are masked
        # out by the gate/Sinkhorn masks, and keeping every lane active avoids a
        # single-active-lane masked load tail case.
        col_load = tl.where(col_mask, col_idx, N - 1)
        col_offsets = col_load.to(tl.int64) * K
        post_col_offsets = (N + col_load).to(tl.int64) * K
        for k_off in tl.range(0, K, BLOCK_K):
            k_offs = k_off + tl.arange(0, BLOCK_K)
            k_mask = k_offs < K
            x_tile = tl.load(x_row + k_offs, mask=k_mask, other=0.0).to(tl.float32)
            sumsq += tl.sum(x_tile * x_tile, axis=0)
            pre_tile = tl.load(
                fn_ptr + col_offsets[:, None] + k_offs[None, :],
                mask=k_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            pre_acc += tl.sum(pre_tile * x_tile[None, :], axis=1)
            post_tile = tl.load(
                fn_ptr + post_col_offsets[:, None] + k_offs[None, :],
                mask=k_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            post_acc += tl.sum(post_tile * x_tile[None, :], axis=1)
            for i in tl.range(0, N):
                comb_offsets = (
                    (2 * N + i.to(tl.int64) * N) * K
                    + col_offsets[:, None]
                    + k_offs[None, :]
                )
                fn_tile = tl.load(
                    fn_ptr + comb_offsets,
                    mask=k_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                comb_acc = tl.where(
                    col_idx[:, None] == i,
                    comb_acc + tl.sum(fn_tile * x_tile[None, :], axis=1)[None, :],
                    comb_acc,
                )

    mean_sq = sumsq / K
    if EPS_OUTSIDE_SQRT:
        inv_rms = 1.0 / (tl.sqrt(mean_sq) + rms_eps)
    else:
        inv_rms = tl.rsqrt(mean_sq + rms_eps)
    pre = _mhc_pre_gates_and_comb_mat(
        pre_acc * inv_rms,
        post_acc * inv_rms,
        comb_acc * inv_rms,
        scale_ptr,
        base_ptr,
        post_ptr,
        comb_ptr,
        tok,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        N,
        N_PAD,
        SINKHORN_REPEAT,
    )
    _mhc_pre_layer_input(
        pre,
        residual_ptr,
        norm_weight_ptr,
        out_ptr,
        tok,
        norm_eps,
        D,
        N,
        N_PAD,
        BLOCK_D,
        HAS_NORM,
    )


@triton.jit(do_not_specialize=["rms_eps"])
def _mhc_pre_proj_kernel(
    x_ptr,
    fn_ptr,
    mixes_ptr,
    rms_eps,
    K: tl.constexpr,
    M: tl.constexpr,
    M_PAD: tl.constexpr,
    M_BLOCK: tl.constexpr,
    BLOCK_K: tl.constexpr,
    EPS_OUTSIDE_SQRT: tl.constexpr,
):
    """Tiled multi-M-block projection fallback for stream counts above 21."""
    tok = tl.program_id(0).to(tl.int64)
    row_block = tl.program_id(1).to(tl.int64)
    m_idx = row_block * M_BLOCK + tl.arange(0, M_BLOCK)
    m_mask = m_idx < M
    fn_rows = fn_ptr + m_idx.to(tl.int64)[:, None] * K
    sumsq = tl.zeros((), dtype=tl.float32)
    mix = tl.zeros((M_BLOCK,), dtype=tl.float32)
    x_row = x_ptr + tok * K
    for k_off in tl.range(0, K, BLOCK_K):
        k_offs = k_off + tl.arange(0, BLOCK_K)
        k_mask = k_offs < K
        x_tile = tl.load(x_row + k_offs, mask=k_mask, other=0.0).to(tl.float32)
        sumsq += tl.sum(x_tile * x_tile, axis=0)
        fn_tile = tl.load(
            fn_rows + k_offs[None, :],
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        mix += tl.sum(fn_tile * x_tile[None, :], axis=1)
    mean_sq = sumsq / K
    if EPS_OUTSIDE_SQRT:
        inv_rms = 1.0 / (tl.sqrt(mean_sq) + rms_eps)
    else:
        inv_rms = tl.rsqrt(mean_sq + rms_eps)
    tl.store(mixes_ptr + tok * M_PAD + m_idx, mix * inv_rms, mask=m_mask)


@triton.jit(
    do_not_specialize=[
        "hc_pre_eps",
        "hc_sinkhorn_eps",
        "hc_post_mult_value",
        "norm_eps",
    ]
)
def _mhc_pre_mix_layer_kernel(
    residual_ptr,
    mixes_ptr,
    scale_ptr,
    base_ptr,
    norm_weight_ptr,
    post_ptr,
    comb_ptr,
    out_ptr,
    hc_pre_eps,
    hc_sinkhorn_eps,
    hc_post_mult_value,
    norm_eps,
    D: tl.constexpr,
    M_PAD: tl.constexpr,
    N: tl.constexpr,
    N_PAD: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_NORM: tl.constexpr,
    SINKHORN_REPEAT: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    pre = _mhc_pre_gates_and_comb_ptr(
        mixes_ptr,
        tok,
        scale_ptr,
        base_ptr,
        post_ptr,
        comb_ptr,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        N,
        N_PAD,
        M_PAD,
        SINKHORN_REPEAT,
    )
    _mhc_pre_layer_input(
        pre,
        residual_ptr,
        norm_weight_ptr,
        out_ptr,
        tok,
        norm_eps,
        D,
        N,
        N_PAD,
        BLOCK_D,
        HAS_NORM,
    )


def mhc_pre(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float | None = None,
    eps_outside_sqrt: bool = False,
):
    """Run Triton-Ascend mHC pre-mix, Sinkhorn and fused input RMSNorm."""
    num_tokens, hc_mult, hidden = residual.shape
    device = residual.device
    post_mix = torch.empty((num_tokens, hc_mult, 1), dtype=torch.float32, device=device)
    comb_mix = torch.empty(
        (num_tokens, hc_mult, hc_mult), dtype=torch.float32, device=device
    )
    layer_input = torch.empty((num_tokens, hidden), dtype=torch.bfloat16, device=device)
    if num_tokens == 0:
        return post_mix, comb_mix, layer_input

    m = hc_mult * (2 + hc_mult)
    k_total = hc_mult * hidden
    m_pad = max(1, triton.next_power_of_2(m))
    n_pad = max(2, triton.next_power_of_2(hc_mult))
    preferred_k = min(
        _PREFERRED_BLOCK_K,
        max(_PREFERRED_TILE_FLOOR, triton.next_power_of_2(k_total)),
    )
    preferred_d = min(
        _PREFERRED_BLOCK_D,
        max(_PREFERRED_TILE_FLOOR, triton.next_power_of_2(hidden)),
    )
    block_d = bounded_tile(n_pad, preferred_d, _LAYER_TILE_ELEMENTS)
    has_norm = norm_weight is not None
    weight = norm_weight if has_norm else residual

    if m_pad <= _MAX_PROJ_M_BLOCK:
        block_k = bounded_tile(n_pad, preferred_k, _PROJ_ROW_TILE_ELEMENTS)
        _mhc_pre_fused_kernel[(num_tokens,)](
            residual,
            fn,
            hc_scale,
            hc_base,
            weight,
            post_mix,
            comb_mix,
            layer_input,
            float(rms_eps),
            float(hc_pre_eps),
            float(hc_sinkhorn_eps),
            float(hc_post_mult_value),
            float(norm_eps) if has_norm else 1.0,
            K=k_total,
            D=hidden,
            N=hc_mult,
            N_PAD=n_pad,
            BLOCK_K=block_k,
            BLOCK_D=block_d,
            EPS_OUTSIDE_SQRT=bool(eps_outside_sqrt),
            HAS_NORM=has_norm,
            SINKHORN_REPEAT=int(sinkhorn_repeat),
            # 4 warps balances vector-core occupancy with the 8K/16K FP32 UB tile budget.
            num_warps=4,
            enable_fp_fusion=False,
        )
        return post_mix, comb_mix, layer_input

    m_block = min(m_pad, _MAX_PROJ_M_BLOCK)
    grid_m = triton.cdiv(m, m_block)
    block_k = bounded_tile(m_block, preferred_k, _PROJ_TILE_ELEMENTS)
    mixes = torch.empty((num_tokens, m_pad), dtype=torch.float32, device=device)
    _mhc_pre_proj_kernel[(num_tokens, grid_m)](
        residual,
        fn,
        mixes,
        float(rms_eps),
        K=k_total,
        M=m,
        M_PAD=m_pad,
        M_BLOCK=m_block,
        BLOCK_K=block_k,
        EPS_OUTSIDE_SQRT=bool(eps_outside_sqrt),
        num_warps=4,
        enable_fp_fusion=False,
    )
    _mhc_pre_mix_layer_kernel[(num_tokens,)](
        residual,
        mixes,
        hc_scale,
        hc_base,
        weight,
        post_mix,
        comb_mix,
        layer_input,
        float(hc_pre_eps),
        float(hc_sinkhorn_eps),
        float(hc_post_mult_value),
        float(norm_eps) if has_norm else 1.0,
        D=hidden,
        M_PAD=m_pad,
        N=hc_mult,
        N_PAD=n_pad,
        BLOCK_D=block_d,
        HAS_NORM=has_norm,
        SINKHORN_REPEAT=int(sinkhorn_repeat),
        num_warps=4,
        enable_fp_fusion=False,
    )
    return post_mix, comb_mix, layer_input
