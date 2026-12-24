from typing import Optional

import torch
import triton
import triton.language as tl
from sgl_kernel_npu.utils.triton_utils import get_device_properties


def _maybe_contiguous(x):
    """Return ``x`` unchanged when already contiguous, else a contiguous copy."""
    return x if x.is_contiguous() else x.contiguous()


def _decode_view(x, varlen):
    """Accept a packed Q/K/V split with dense heads and a gap between tokens."""
    width = x.size(-2) * x.size(-1)
    if x.is_contiguous():
        return x, width
    step = x.stride(1 if varlen else 0)
    if (
        x.stride(-1) == 1
        and x.stride(-2) == x.size(-1)
        and step >= width
        and (not varlen or x.size(0) == 1)
    ):
        return x, step
    return x.contiguous(), width


@triton.heuristics(
    {
        "USE_INITIAL_STATE": lambda args: args["h0_source"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.jit(do_not_specialize=["T", "N", "NHV"])
def _fused_sigmoid_gating_delta_rule_update_decode_kernel(
    A_log,
    a,
    dt_bias,
    softplus_beta,
    softplus_threshold,
    q,
    k,
    v,
    b,
    o,
    h0_source,
    h0_indices,
    cu_seqlens,
    scale,
    T,
    N,
    NHV,
    Q_STEP: tl.constexpr,
    K_STEP: tl.constexpr,
    V_STEP: tl.constexpr,
    B: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    BHV: tl.constexpr,
    OVERSUB: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
):
    """
    Decode-optimized fused gating + recurrent delta rule update.
    """
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    total_tiles = N * NHV

    o_k = tl.arange(0, BK)
    o_base_v = tl.arange(0, BV)
    mask_k = o_k < K

    NV = tl.cdiv(V, BV)

    for g_idx in tl.range(pid, total_tiles, num_programs):
        i_n = g_idx // NHV
        i_nhv = g_idx % NHV

        if IS_VARLEN:
            bos = tl.load(cu_seqlens + i_n).to(tl.int64)
            eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
            t_len = (eos - bos).to(tl.int32)
        else:
            bos = i_n * T
            t_len = T

        for i_bhv in tl.static_range(0, BHV):
            i_hv = i_nhv * BHV + i_bhv
            i_h = i_hv // (HV // H)

            # Gating: compute once per (sequence, value-head).
            b_A_log = tl.load(A_log + i_hv).to(tl.float32)
            b_a = tl.load(a + bos * HV + i_hv).to(tl.float32)
            b_dt_bias = tl.load(dt_bias + i_hv).to(tl.float32)
            b_b = tl.load(b + bos * HV + i_hv).to(tl.float32)

            x = b_a + b_dt_bias
            beta_x = softplus_beta * x
            softplus_x = tl.where(
                beta_x <= softplus_threshold,
                (1.0 / softplus_beta) * tl.log(1.0 + tl.exp(beta_x)),
                x,
            )
            b_g = -tl.exp(b_A_log) * softplus_x
            b_decay = tl.exp(b_g)
            b_beta = 1.0 / (1.0 + tl.exp(-b_b))

            # q/k are shared across the value dimension; set pointers once.
            p_q = q + bos * Q_STEP + i_h * K + o_k
            p_k = k + bos * K_STEP + i_h * K + o_k

            for i_v in tl.range(0, NV):
                o_v = i_v * BV + o_base_v
                mask_v = o_v < V
                mask_h = mask_v[:, None] & mask_k[None, :]

                p_v = v + bos * V_STEP + i_hv * V + o_v
                p_o = o + (bos * HV + i_hv) * V + o_v

                if USE_INITIAL_STATE:
                    idx = tl.load(h0_indices + i_n)
                    p_h0 = (
                        h0_source
                        + idx * HV * K * V
                        + i_hv * K * V
                        + o_v[:, None] * K
                        + o_k[None, :]
                    )

                for i in tl.range(0, t_len):
                    b_q = tl.load(p_q + i * Q_STEP, mask=mask_k).to(tl.float32)
                    b_k = tl.load(p_k + i * K_STEP, mask=mask_k).to(tl.float32)
                    b_v = tl.load(p_v + i * V_STEP, mask=mask_v).to(tl.float32)

                    if USE_INITIAL_STATE:
                        if idx >= 0:
                            b_h = tl.load(p_h0 + i * HV * K * V, mask=mask_h).to(
                                tl.float32
                            )
                        else:
                            b_h = tl.zeros([BV, BK], dtype=tl.float32)
                    else:
                        b_h = tl.zeros([BV, BK], dtype=tl.float32)

                    if USE_QK_L2NORM_IN_KERNEL:
                        b_q = b_q / (tl.sqrt(tl.sum(b_q * b_q)) + 1e-6)
                        b_k = b_k / (tl.sqrt(tl.sum(b_k * b_k)) + 1e-6)

                    b_q = b_q * scale

                    # Recurrent delta rule update. b_h is [BV, BK] (V row, K col).
                    b_h *= b_decay
                    b_v -= tl.sum(b_h * b_k[None, :], 1)
                    b_v *= b_beta
                    b_h += b_k[None, :] * b_v[:, None]
                    b_o = tl.sum(b_h * b_q[None, :], 1)

                    if USE_INITIAL_STATE:
                        if idx >= 0:
                            tl.store(
                                p_h0 + i * HV * K * V,
                                b_h.to(h0_source.dtype.element_ty),
                                mask=mask_h,
                            )

                    tl.store(p_o + i * HV * V, b_o.to(o.dtype.element_ty), mask=mask_v)


def fused_sigmoid_gating_delta_rule_update_decode_npu(
    A_log: torch.Tensor,
    a: torch.Tensor,
    dt_bias: torch.Tensor,
    softplus_beta: float,
    softplus_threshold: float,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    b: torch.Tensor,
    initial_state_source: torch.Tensor,
    initial_state_indices: torch.Tensor,
    scale: Optional[float] = None,
    use_qk_l2norm_in_kernel: bool = False,
    cu_seqlens: Optional[torch.Tensor] = None,
):
    # The NPU backend splits packed convolution output into token-strided views.
    A_log = _maybe_contiguous(A_log)
    a = _maybe_contiguous(a)
    dt_bias = _maybe_contiguous(dt_bias)
    q, q_step = _decode_view(q, cu_seqlens is not None)
    k, k_step = _decode_view(k, cu_seqlens is not None)
    v, v_step = _decode_view(v, cu_seqlens is not None)
    b = _maybe_contiguous(b)
    initial_state_source = _maybe_contiguous(initial_state_source)
    initial_state_indices = _maybe_contiguous(initial_state_indices)
    if cu_seqlens is not None:
        cu_seqlens = _maybe_contiguous(cu_seqlens)

    with torch.npu.device(q.device.index):
        B, T, H, K = q.shape
        HV = v.shape[2]
        V = v.shape[-1]
        N = B if cu_seqlens is None else len(cu_seqlens) - 1

        # Single-token decode only.  In varlen mode q.shape[1] is the total
        # token count across the batch and must equal the sequence count.
        if cu_seqlens is None:
            if T != 1:
                raise ValueError(
                    f"decode kernel only supports T=1 per sequence, got T={T}"
                )
        elif T != N:
            raise ValueError(
                "decode kernel only supports 1 token per sequence, got "
                f"{T} tokens across {N} sequences"
            )

        BK = triton.next_power_of_2(K)
        BV = min(triton.next_power_of_2(V), 64)
        NK = triton.cdiv(K, BK)
        NV = triton.cdiv(V, BV)
        assert NK == 1, "NK > 1 is not supported in the decode-optimized kernel"

        if scale is None:
            scale = K**-0.5
        else:
            assert scale > 0, "scale must be positive"

        # Each program handles exactly one value head.
        BHV = 1
        NHV = HV

        o = q.new_empty(B, T, HV, V)

        # 1-D grid sized to the AIV vector core count; num_warps=4 was tuned for
        # small-batch decode. Oversubscription does not help because the loop
        # trip count is already small.
        num_aicore, num_vectorcore = get_device_properties()
        OVERSUB = 1
        num_programs = min(N * NHV, num_vectorcore * OVERSUB)
        num_programs = max(1, num_programs)
        grid = (num_programs,)

        num_warps = 4
        num_stages = 1

        _fused_sigmoid_gating_delta_rule_update_decode_kernel[grid](
            A_log=A_log,
            a=a,
            dt_bias=dt_bias,
            softplus_beta=softplus_beta,
            softplus_threshold=softplus_threshold,
            q=q,
            k=k,
            v=v,
            b=b,
            o=o,
            h0_source=initial_state_source,
            h0_indices=initial_state_indices,
            cu_seqlens=cu_seqlens,
            scale=scale,
            T=T,
            N=N,
            NHV=NHV,
            Q_STEP=q_step,
            K_STEP=k_step,
            V_STEP=v_step,
            B=B,
            H=H,
            HV=HV,
            K=K,
            V=V,
            BK=BK,
            BV=BV,
            BHV=BHV,
            OVERSUB=OVERSUB,
            USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
            num_warps=num_warps,
            num_stages=num_stages,
            multibuffer=False,
        )
        return o
