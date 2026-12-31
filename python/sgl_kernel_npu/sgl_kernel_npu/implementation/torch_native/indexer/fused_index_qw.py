"""Independent RoPE and MXFP4 reference for the Index-Q epilogue."""

import torch

from ..quant.dynamic import dynamic_mx_quant


def fused_index_qw(q, cos, sin, w, weight_scale, native_weights):
    # Like the MX reference, run on CPU only for explicit accuracy comparisons.
    x = q.cpu()
    tail = x[..., 64:].float()
    rotated = torch.stack((-tail[..., 1::2], tail[..., ::2]), dim=-1).flatten(-2)
    y = tail * cos.cpu().float()[:, None, :] + rotated * sin.cpu().float()[:, None, :]
    bf16 = torch.cat((x[..., :64], y.bfloat16()), dim=-1)
    packed, scales = dynamic_mx_quant(bf16)
    weights = (w.cpu().float() * weight_scale).bfloat16()
    if not native_weights:
        weights = weights.float()
    return packed.to(q.device), scales.to(q.device), weights.to(q.device)
