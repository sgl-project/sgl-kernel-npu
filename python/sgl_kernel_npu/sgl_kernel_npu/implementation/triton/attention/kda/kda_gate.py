from typing import Optional

import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[triton.Config({"BT": bt}) for bt in (32, 64, 128)],
    key=["H", "D"],
)
@triton.jit(
    do_not_specialize=["T", "stride_gt", "stride_gd", "stride_a", "stride_bias"],
)
def _kda_gate_fwd_kernel(
    g,
    A,
    y,
    g_bias,
    beta: tl.constexpr,
    threshold: tl.constexpr,
    lower_bound: tl.constexpr,
    T,
    H: tl.constexpr,
    D: tl.constexpr,
    stride_gt,
    stride_gd,
    stride_a,
    stride_bias,
    BT: tl.constexpr,
    BD: tl.constexpr,
    PACKED: tl.constexpr,
):
    """0728-compatible FP32 KDA gate activation for Ascend verify."""
    i_t, i_h = tl.program_id(0) // H, tl.program_id(0) % H
    n_t = i_t * BT

    stride_row = H * D
    if PACKED:
        stride_gt, stride_gd, stride_a, stride_bias = stride_row, 1, 1, 1
    if not PACKED:
        i_h = i_h.to(tl.int64)
    neg_exp_a = -tl.exp(tl.load(A + i_h * stride_a).to(tl.float32))
    gate_ptr = tl.make_block_ptr(
        base=g + i_h * D * stride_gd,
        shape=(T, D),
        strides=(stride_gt, stride_gd),
        offsets=(n_t, 0),
        block_shape=(BT, BD),
        order=(1, 0),
    )
    out_ptr = tl.make_block_ptr(
        base=y + i_h * D,
        shape=(T, D),
        strides=(stride_row, 1),
        offsets=(n_t, 0),
        block_shape=(BT, BD),
        order=(1, 0),
    )
    gate = tl.load(gate_ptr, boundary_check=(0, 1)).to(tl.float32)
    if g_bias is not None:
        offsets = tl.arange(0, BD)
        bias = tl.load(
            g_bias + (i_h * D + offsets) * stride_bias,
            mask=offsets < D,
            other=0.0,
        ).to(tl.float32)
        gate += bias[None, :]

    if lower_bound is not None:
        activated = lower_bound * tl.sigmoid(-neg_exp_a * gate)
    else:
        scaled = gate * beta
        softplus = tl.where(
            scaled > threshold,
            gate,
            tl.log(1.0 + tl.exp(scaled)) / beta,
        )
        activated = neg_exp_a * softplus
    tl.store(out_ptr, activated.to(y.dtype.element_ty), boundary_check=(0, 1))


def fused_kda_gate(
    gate: torch.Tensor,
    A_log: torch.Tensor,
    head_dim: int,
    *,
    gate_bias: Optional[torch.Tensor] = None,
    beta: float = 1.0,
    threshold: float = 20.0,
    lower_bound: Optional[float] = None,
) -> torch.Tensor:
    """Apply the 0728 model-side KDA gate contract without touching GPU code."""
    shape = gate.shape
    hidden = shape[-1]
    if hidden and gate.is_contiguous():
        tokens = gate.numel() // hidden
        stride_gt, stride_gd = hidden, 1
    elif len(shape) == 3 and hidden and gate.stride(0) == shape[1] * gate.stride(1):
        # Batch and token axes can be collapsed without packing this projection.
        tokens = shape[0] * shape[1]
        _, stride_gt, stride_gd = gate.stride()
    else:
        if len(shape) != 2 or not hidden:
            gate = gate.reshape(-1, hidden)
        tokens = gate.shape[0]
        stride_gt, stride_gd = gate.stride()
    heads = A_log.numel()
    if heads * head_dim != hidden:
        raise ValueError("KDA gate shape does not match A_log and head_dim")
    if gate_bias is not None and gate_bias.numel() != hidden:
        raise ValueError("KDA gate bias shape does not match the gate")

    stride_a = stride_bias = 1
    if not A_log.is_contiguous():
        if A_log.ndim != 1:
            A_log = A_log.flatten()
        stride_a = A_log.stride(0)
    if gate_bias is not None and not gate_bias.is_contiguous():
        if gate_bias.ndim != 1:
            gate_bias = gate_bias.flatten()
        stride_bias = gate_bias.stride(0)

    output = gate.new_empty((*shape[:-1], heads, head_dim), dtype=torch.float32)
    grid = lambda meta: (triton.cdiv(tokens, meta["BT"]) * heads,)
    _kda_gate_fwd_kernel[grid](
        gate,
        A_log,
        output,
        gate_bias,
        beta,
        threshold,
        lower_bound,
        tokens,
        heads,
        head_dim,
        stride_gt,
        stride_gd,
        stride_a,
        stride_bias,
        BD=triton.next_power_of_2(head_dim),
        PACKED=stride_gt == hidden and stride_gd == stride_a == stride_bias == 1,
    )
    return output
