import math

import torch


def ple_gate(key, value, hidden, norm_key_w, norm_query_w, norm_conv_w, eps):
    rows, hidden_size = value.shape

    def normalize(x, weight):
        fp = x.float().reshape(rows, 4, hidden_size)
        rms = torch.rsqrt(fp.square().mean(-1, keepdim=True) + eps)
        return (fp * rms * (1 + weight.float().view(4, hidden_size))).to(x.dtype)

    key = normalize(key, norm_key_w)
    query = normalize(hidden, norm_query_w)
    dot = (key * query).sum(-1, keepdim=True) / math.sqrt(hidden_size)
    gate = (dot.sign() * dot.abs().clamp_min(1e-6).sqrt()).sigmoid()
    gated = gate * value[:, None, :]
    return gated.flatten(1), normalize(gated, norm_conv_w).flatten(1)
