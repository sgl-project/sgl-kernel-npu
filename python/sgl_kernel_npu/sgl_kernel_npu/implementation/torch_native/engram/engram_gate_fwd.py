"""Independent PyTorch reference for the fused Engram gate forward."""

import math

import torch

from ...utils.device_utils import is_arch35


def engram_gate_fwd(
    hidden_states: torch.Tensor,
    kv: torch.Tensor,
    weight_xk_fused: torch.Tensor,
    weight_value: torch.Tensor | None,
    eps: float,
    clamp_value: float,
    save_for_backward: bool = True,
    image_token_mask: torch.Tensor | None = None,
    inplace: bool = False,
):
    """Reference implementation of the per-copy Engram RMSNorm gate."""
    if hidden_states.ndim != 3 or kv.ndim != 3:
        raise ValueError("hidden_states and kv must be 3-D")
    if hidden_states.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("hidden_states must be bfloat16 or float32")
    if kv.dtype != torch.bfloat16:
        raise ValueError("kv must be bfloat16")
    if weight_xk_fused.dtype != torch.float32:
        raise ValueError("weight_xk_fused must be float32")
    if save_for_backward and inplace:
        raise ValueError("inplace cannot be combined with save_for_backward")
    tokens, hc_mult, hidden_size = hidden_states.shape
    if hc_mult != 4:
        raise ValueError("engram_gate_fwd requires hc_mult == 4")
    if hidden_size <= 0:
        raise ValueError("hidden_states hidden_size must be positive")
    if kv.shape != (tokens, hc_mult + 1, hidden_size):
        raise ValueError("kv must have shape [T, hc_mult + 1, D]")
    if weight_xk_fused.shape != (hc_mult, hidden_size):
        raise ValueError("weight_xk_fused must have shape [hc_mult, D]")
    if weight_value is not None:
        if weight_value.shape != (hidden_size,):
            raise ValueError("weight_value must have shape [D]")
        if weight_value.dtype not in (torch.bfloat16, torch.float32):
            raise ValueError("weight_value must be bfloat16 or float32")
    if image_token_mask is not None:
        if image_token_mask.shape != (tokens,) or image_token_mask.dtype != torch.bool:
            raise ValueError("image_token_mask must be a bool tensor [T]")
    if (
        not math.isfinite(eps)
        or eps <= 0
        or not math.isfinite(clamp_value)
        or clamp_value < 0
    ):
        raise ValueError("eps must be positive finite and clamp_value nonnegative")

    output = hidden_states if inplace else torch.empty_like(hidden_states)
    if tokens == 0:
        if not save_for_backward:
            return output, None, None, None, None
        dot = torch.empty(
            (0, hc_mult), dtype=torch.float32, device=hidden_states.device
        )
        return (
            output,
            dot,
            torch.empty_like(dot),
            torch.empty_like(dot),
            torch.empty(
                (0, hc_mult + (weight_value is not None)),
                dtype=torch.float32,
                device=hidden_states.device,
            ),
        )

    x = hidden_states.float()
    keys = kv[:, :hc_mult, :].float()
    value = kv[:, hc_mult, :].float()
    weight = weight_xk_fused.float()
    rstd_x = torch.rsqrt(x.square().mean(-1) + eps)
    rstd_k = torch.rsqrt(keys.square().mean(-1) + eps)
    raw_dot = ((x * weight) * keys).sum(-1)
    dot = raw_dot * rstd_x * rstd_k * hidden_size**-0.5
    magnitude = dot.abs().clamp_min(clamp_value).sqrt()
    if dot.device.type == "npu":
        negative = dot < 0 if is_arch35() else dot.view(torch.int32) < 0
    else:
        negative = torch.signbit(dot)
    signed_root = torch.where(negative, -magnitude, magnitude)
    gate = torch.sigmoid(signed_root)

    rstd_kv = rstd_k
    if weight_value is not None:
        rstd_v = torch.rsqrt(value.square().mean(-1) + eps)
        value = value * rstd_v.unsqueeze(-1) * weight_value.float()
        rstd_kv = torch.cat((rstd_k, rstd_v.unsqueeze(-1)), dim=-1)

    out = x + gate.unsqueeze(-1) * value.unsqueeze(-2)
    out = out.to(hidden_states.dtype)
    if image_token_mask is not None:
        out = torch.where(image_token_mask[:, None, None], hidden_states, out)
    if inplace:
        hidden_states.copy_(out)
        output = hidden_states
    else:
        output.copy_(out)

    if not save_for_backward:
        return output, None, None, None, None
    return output, raw_dot, gate, rstd_x, rstd_kv
