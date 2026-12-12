"""Independent CPU FP64 HC reference, returned on the input device.

Explicit reference only: host transfers are outside capture.
"""

import math

import torch


def _ref_hc(op, args):
    """CPU FP64, with BF16 rounding only at the public output boundary."""
    tensors = [v.detach().cpu() for v in args if isinstance(v, torch.Tensor)]
    hc, hs = args[-2], args[-1]
    rows = tensors[0].shape[0]
    width = hs if op == "mix" else hc * hs
    result = torch.empty((rows, width), dtype=torch.bfloat16, device="cpu")
    weights = [v.double() for v in (tensors[1:] if op != "combine" else tensors[3:])]
    for start in range(0, rows, 64):
        stop = min(rows, start + 64)
        x = tensors[0][start:stop].double()
        if op == "mix":
            low = x @ weights[0].T / hc
            hidden = low / (1 + torch.exp(-low))
            gates = 1 / (1 + torch.exp(-(hidden @ weights[1].T)))
            y = (gates.reshape(-1, hc, hs) * x.reshape(-1, hc, hs)).sum(1) / hc
        else:
            residual, normed = [v[start:stop].double() for v in tensors[1:3]]
            logits = normed @ weights[0].T / hc
            gate = 2 / (1 + torch.exp(-logits))
            y = (
                residual.reshape(-1, hc, hs) + gate[:, :, None] * x[:, None, :]
            ).flatten(1)
        result[start:stop] = y.to(torch.bfloat16)
    return result


def mix(x, down, up, hc, hs, return_extra_rows: int = 0):
    lowrank = up.shape[1]
    y = _ref_hc("mix", (x, down[:lowrank], up, hc, hs)).to(x.device)
    if return_extra_rows > 0:
        extra = (
            (
                x.detach().cpu().double()
                @ down[lowrank : lowrank + return_extra_rows].detach().cpu().double().T
            )
            .to(torch.bfloat16)
            .to(x.device)
        )
        return y, extra
    return y


def combine(
    block,
    residual,
    normed,
    weight,
    hc,
    hs,
    norm_weight=None,
    norm_eps=1e-6,
    precomputed_gates=None,
):
    if norm_weight is not None:
        if (
            not isinstance(norm_weight, torch.Tensor)
            or norm_weight.ndim != 1
            or norm_weight.shape != (hc * hs,)
            or norm_weight.dtype != torch.bfloat16
            or norm_weight.device != block.device
            or not norm_weight.is_contiguous()
        ):
            raise ValueError(
                f"norm_weight must be contiguous 1D bfloat16 tensor of shape ({hc * hs},) on {block.device}"
            )
        if not (
            isinstance(norm_eps, (int, float))
            and not isinstance(norm_eps, bool)
            and math.isfinite(norm_eps)
            and norm_eps > 0
        ):
            raise ValueError(
                f"norm_eps must be a positive finite float, got {norm_eps!r}"
            )
    if precomputed_gates is not None:
        rows = block.shape[0]
        b_cpu = block.detach().cpu().double()
        r_cpu = residual.detach().cpu().double().reshape(rows, hc, hs)
        g_cpu = precomputed_gates.detach().cpu().double() / hc
        gate = 2.0 / (1.0 + torch.exp(-g_cpu))
        combined = (
            (r_cpu + gate[:, :, None] * b_cpu[:, None, :]).flatten(1).to(torch.bfloat16)
        )
    else:
        combined = _ref_hc("combine", (block, residual, normed, weight, hc, hs))
    if norm_weight is None:
        return combined.to(block.device)
    nw = norm_weight.detach().cpu().double().reshape(1, hc, hs) + 1.0
    rows = combined.shape[0]
    normed_out = torch.empty_like(combined)
    for start in range(0, rows, 64):
        stop = min(rows, start + 64)
        x = combined[start:stop].double().reshape(-1, hc, hs)
        var = (x * x).mean(dim=-1, keepdim=True)
        y = (x * torch.rsqrt(var + float(norm_eps)) * nw).flatten(1)
        normed_out[start:stop] = y.to(torch.bfloat16)
    return combined.to(block.device), normed_out.to(block.device)
