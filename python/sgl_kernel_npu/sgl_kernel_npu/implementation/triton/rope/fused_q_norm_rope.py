"""Triton-Ascend fused per-head RMSNorm + partial interleaved RoPE."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["eps", "num_heads", "in_stride_batch", "pos_stride"])
def _fused_q_norm_rope_kernel(
    q_in_ptr,
    q_out_ptr,
    freqs_ptr,
    positions_ptr,
    eps,
    num_heads,
    HEAD_DIM: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    NOPE_DIM: tl.constexpr,
    in_stride_batch,
    pos_stride,
    APPLY_NORM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    batch = tl.program_id(0).to(tl.int64)
    pos = tl.load(positions_ptr + batch * pos_stride).to(tl.int64)

    # Load the interleaved (cos, sin) row once and deinterleave it in-register;
    # every head of this batch reuses the same rotation factors.
    r_offs = tl.arange(0, BLOCK_R)
    r_mask = r_offs < ROPE_DIM
    freqs = tl.load(freqs_ptr + pos * ROPE_DIM + r_offs, mask=r_mask, other=0.0).to(
        tl.float32
    )
    cos, sin = tl.split(tl.reshape(freqs, (BLOCK_R // 2, 2)))

    n_offs = tl.arange(0, BLOCK_N)
    n_mask = n_offs < NOPE_DIM

    in_batch = q_in_ptr + batch * in_stride_batch
    out_batch = q_out_ptr + batch * num_heads * HEAD_DIM
    for head in tl.range(0, num_heads):
        h = head.to(tl.int64)
        in_base = in_batch + h * HEAD_DIM
        out_base = out_batch + h * HEAD_DIM

        # Nope and tail are disjoint contiguous slices of one row; load each
        # once and reuse for both the RMSNorm sum and the stores. The tail is
        # deinterleaved before the reduction so every reduction and the
        # rotation operate on the same split layout.
        tail = tl.load(in_base + NOPE_DIM + r_offs, mask=r_mask, other=0.0).to(
            tl.float32
        )
        x0, x1 = tl.split(tl.reshape(tail, (BLOCK_R // 2, 2)))
        if APPLY_NORM:
            tail_sumsq = tl.sum(x0 * x0, axis=0) + tl.sum(x1 * x1, axis=0)
            if NOPE_DIM > 0:
                nope = tl.load(in_base + n_offs, mask=n_mask, other=0.0).to(tl.float32)
                sumsq = tail_sumsq + tl.sum(nope * nope, axis=0)
            else:
                sumsq = tail_sumsq
            factor = tl.rsqrt(sumsq / HEAD_DIM + eps)
            if NOPE_DIM > 0:
                nope_norm = (nope * factor).to(q_in_ptr.dtype.element_ty)
                tl.store(out_base + n_offs, nope_norm, mask=n_mask)
            x0 = (x0 * factor).to(q_in_ptr.dtype.element_ty).to(tl.float32)
            x1 = (x1 * factor).to(q_in_ptr.dtype.element_ty).to(tl.float32)
        else:
            if NOPE_DIM > 0:
                tl.store(
                    out_base + n_offs,
                    tl.load(in_base + n_offs, mask=n_mask, other=0.0),
                    mask=n_mask,
                )

        out0 = x0 * cos - x1 * sin
        out1 = x0 * sin + x1 * cos
        rotated = tl.reshape(
            tl.join(
                out0.to(q_out_ptr.dtype.element_ty),
                out1.to(q_out_ptr.dtype.element_ty),
            ),
            (BLOCK_R,),
        )
        tl.store(out_base + NOPE_DIM + r_offs, rotated, mask=r_mask)


def fused_q_norm_rope(q_input, q_output, eps, freqs_cis, positions):
    """Write per-head norm(optional) + interleaved tail RoPE into ``q_output``.

    Wrapper validation guarantees ``2 <= head_dim <= 2048`` (bounding the live
    FP32 ``BLOCK_N``/``BLOCK_R`` vectors within the UB budget), unit last stride
    and ``stride(-2) == head_dim`` on ``q_input``, and contiguous non-aliasing
    ``q_output`` and ``freqs_cis``.
    """
    if q_input.device.type != "npu":
        raise ValueError(
            f"Triton fused_q_norm_rope requires NPU tensors, got {q_input.device}."
        )
    batch, num_heads, head_dim = q_input.shape
    if batch == 0 or num_heads == 0:
        return q_output

    if freqs_cis.dtype == torch.complex64:
        freqs_real = torch.view_as_real(freqs_cis).flatten(-2)
    else:
        freqs_real = freqs_cis
    rope_dim = freqs_real.shape[-1]
    nope_dim = head_dim - rope_dim

    block_n = max(1, triton.next_power_of_2(nope_dim))
    block_r = max(2, triton.next_power_of_2(rope_dim))
    _fused_q_norm_rope_kernel[(batch,)](
        q_input,
        q_output,
        freqs_real,
        positions,
        float(eps) if eps is not None else 0.0,
        num_heads,
        HEAD_DIM=head_dim,
        ROPE_DIM=rope_dim,
        NOPE_DIM=nope_dim,
        in_stride_batch=q_input.stride(0),
        pos_stride=positions.stride(0),
        APPLY_NORM=eps is not None,
        BLOCK_N=block_n,
        BLOCK_R=block_r,
    )
    return q_output
