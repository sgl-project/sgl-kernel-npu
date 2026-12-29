"""Independent PyTorch reference for the fused Engram gate forward."""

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
    _, hc_mult, hidden_size = hidden_states.shape
    x = hidden_states.float()
    keys = kv[:, :hc_mult, :].float()
    value = kv[:, hc_mult, :].float()
    weight = weight_xk_fused.float()
    rstd_x = torch.rsqrt(x.square().mean(-1) + eps)
    rstd_k = torch.rsqrt(keys.square().mean(-1) + eps)
    raw_dot = ((x * weight) * keys).sum(-1)
    dot = raw_dot * (rstd_x * rstd_k) * hidden_size**-0.5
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
        out = hidden_states

    if not save_for_backward:
        return out, None, None, None, None
    return out, raw_dot, gate, rstd_x, rstd_kv
