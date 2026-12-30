# SPDX-License-Identifier: Apache-2.0

import torch


def split_qkv_rope(projection, cos, sin, *, out):
    tokens, heads, dim = out[0].shape
    parts = projection.view(tokens, len(out), heads, dim).unbind(1)
    c = cos[:, None, : dim // 2]
    s = sin[:, None, : dim // 2]
    for part, dest in zip(parts[:-1], out[:-1]):
        left, right = part.float().chunk(2, dim=-1)
        rotated = torch.cat((left * c - right * s, right * c + left * s), dim=-1)
        dest.copy_(rotated)
    out[-1].copy_(parts[-1])
    return out
