"""Grouped LayerNorm/RMSNorm and gating on prepared tensor views."""

import torch

from ....utils.norm_utils import validate_gate_activation


def layer_norm_fwd(
    x,
    weight,
    bias,
    z,
    out,
    mean,
    rstd,
    eps,
    norm_before_gate,
    is_rms_norm,
    activation=None,
):
    activation = validate_gate_activation(activation)
    values = x.float()
    if z is None:
        gate = None
    else:
        zf = z.float()
        gate = torch.sigmoid(zf) if activation == "sigmoid" else zf * torch.sigmoid(zf)
    if gate is not None and not norm_before_gate:
        values = values * gate
    if is_rms_norm:
        centered = values
    else:
        averages = values.mean(-1)
        if mean is not None:
            mean.copy_(averages)
        centered = values - averages.unsqueeze(-1)
    inverse = 1.0 / torch.sqrt(centered.square().mean(-1) + eps)
    if rstd is not None:
        rstd.copy_(inverse)
    output = centered * inverse.unsqueeze(-1) * weight.float()
    if bias is not None:
        output = output + bias.float()
    if gate is not None and norm_before_gate:
        output = output * gate
    out.copy_(output)
