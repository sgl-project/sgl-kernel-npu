"""Fused RMSNorm + HC projection + sigmoid gate + weighted stream reduction."""

import torch
import triton
import triton.language as tl

from .common import bounded_tile

# FP32 element budget for each live 2D HC tile: the pass-1 FN tile is
# HC_BLOCK x BLOCK_K and the pass-2 residual tile is HC_BLOCK x BLOCK_D.
_TILE_ELEMENT_BUDGET = 16384
# Preferred 1D tile lengths before the element budget is applied. Larger
# stream counts reduce the tiles to stay under the same element budget.
_PREFERRED_BLOCK_K = 4096
_PREFERRED_BLOCK_D = 1024


@triton.jit(do_not_specialize=["norm_eps", "hc_eps"])
def _fused_hc_head_kernel(
    x_ptr,
    fn_ptr,
    scale_ptr,
    base_ptr,
    y_ptr,
    norm_eps,
    hc_eps,
    K_TOTAL: tl.constexpr,
    HIDDEN: tl.constexpr,
    HC_MULT: tl.constexpr,
    HC_BLOCK: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
    EPS_OUTSIDE_SQRT: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)

    m_idx = tl.arange(0, HC_BLOCK)
    m_mask = m_idx < HC_MULT
    x_row = x_ptr + pid * K_TOTAL

    # Hoist the 64-bit hc_fn row base outside the reduction loop.
    fn_rows = fn_ptr + m_idx.to(tl.int64)[:, None] * K_TOTAL
    sumsq = tl.zeros((), dtype=tl.float32)
    mix = tl.zeros((HC_BLOCK,), dtype=tl.float32)
    for k_off in tl.range(0, K_TOTAL, BLOCK_K):
        k_offs = k_off + tl.arange(0, BLOCK_K)
        k_mask = k_offs < K_TOTAL
        x_tile = tl.load(x_row + k_offs, mask=k_mask, other=0.0).to(tl.float32)
        sumsq += tl.sum(x_tile * x_tile, axis=0)

        fn_tile = tl.load(
            fn_rows + k_offs[None, :],
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        mix += tl.sum(fn_tile * x_tile[None, :], axis=1)

    if EPS_OUTSIDE_SQRT:
        inv_rms = 1.0 / (tl.sqrt(sumsq / K_TOTAL) + norm_eps)
    else:
        inv_rms = tl.rsqrt(sumsq / K_TOTAL + norm_eps)

    scale = tl.load(scale_ptr).to(tl.float32)
    base = tl.load(base_ptr + m_idx, mask=m_mask, other=0.0).to(tl.float32)
    gate = tl.sigmoid(mix * inv_rms * scale + base) + hc_eps

    # Pass 2: reduce the original (unnormalized) streams with the FP32 gates.
    y_row = y_ptr + pid * HIDDEN
    m_base = m_idx.to(tl.int64) * HIDDEN
    for d_off in tl.range(0, HIDDEN, BLOCK_D):
        d_offs = d_off + tl.arange(0, BLOCK_D)
        d_mask = d_offs < HIDDEN
        x_mask = m_mask[:, None] & d_mask[None, :]
        x_block = tl.load(
            x_row + m_base[:, None] + d_offs[None, :],
            mask=x_mask,
            other=0.0,
        ).to(tl.float32)
        y_block = tl.sum(gate[:, None] * x_block, axis=0)
        tl.store(
            y_row + d_offs,
            y_block.to(y_ptr.dtype.element_ty),
            mask=d_mask,
        )


def fused_hc_head(
    x: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    norm_eps: float,
    hc_eps: float,
    eps_outside_sqrt: bool = False,
) -> torch.Tensor:
    """Return the FP32-computed, x.dtype HC-head output [T, D]."""
    num_tokens, hc_mult, hidden = x.shape
    output = torch.empty((num_tokens, hidden), dtype=x.dtype, device=x.device)
    if num_tokens == 0:
        return output

    # Keep HC_BLOCK >= 2 to avoid a BiShengIR memref.collapse_shape stride
    # mismatch when K_TOTAL == 1, HC_BLOCK == 1, and BLOCK_K > 1.
    hc_block = max(2, triton.next_power_of_2(hc_mult))
    block_k = bounded_tile(hc_block, _PREFERRED_BLOCK_K, _TILE_ELEMENT_BUDGET)
    block_d = bounded_tile(hc_block, _PREFERRED_BLOCK_D, _TILE_ELEMENT_BUDGET)
    _fused_hc_head_kernel[(num_tokens,)](
        x,
        hc_fn,
        hc_scale,
        hc_base,
        output,
        float(norm_eps),
        float(hc_eps),
        K_TOTAL=hc_mult * hidden,
        HIDDEN=hidden,
        HC_MULT=hc_mult,
        HC_BLOCK=hc_block,
        BLOCK_K=block_k,
        BLOCK_D=block_d,
        EPS_OUTSIDE_SQRT=bool(eps_outside_sqrt),
        # 4 warps balances vector-core occupancy with the 16K-element FP32 UB tile budget.
        num_warps=4,
        enable_fp_fusion=False,
    )
    return output
