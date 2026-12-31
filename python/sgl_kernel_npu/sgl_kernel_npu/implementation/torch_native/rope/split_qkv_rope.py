# SPDX-License-Identifier: Apache-2.0

import torch


def split_qkv_rope(projection, cos, sin, *, out, head_first=False):
    # Write through token-major views so both layouts use the same reference.
    dests = tuple(x.transpose(0, 1) for x in out) if head_first else out
    tokens, heads, dim = dests[0].shape
    parts = projection.view(tokens, len(out), heads, dim).unbind(1)
    c = cos[:, None, : dim // 2]
    s = sin[:, None, : dim // 2]
    for part, dest in zip(parts[:-1], dests[:-1]):
        left, right = part.float().chunk(2, dim=-1)
        rotated = torch.cat((left * c - right * s, right * c + left * s), dim=-1)
        dest.copy_(rotated)
    dests[-1].copy_(parts[-1])
    return out
