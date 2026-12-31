"""Reference for interleaved compressed KV RoPE and Index-K preparation."""

import torch


def compressed_index_rope(latent, positions, slots, cos_table, sin_table):
    valid = (positions >= 0) & (positions < cos_table.size(0))
    pos = positions.masked_fill(~valid, 0)
    cos = cos_table.index_select(0, pos)
    sin = sin_table.index_select(0, pos)
    width = cos.shape[-1]
    tail = latent[:, -width:].float()
    rotated = torch.stack((-tail[:, 1::2], tail[:, ::2]), dim=-1).flatten(1)
    # Match the BF16 coefficient rounding of the original KV path.
    y = tail * cos.bfloat16().float() + rotated * sin.bfloat16().float()
    kv = torch.cat((latent[:, :-width], y.bfloat16()), dim=-1)
    return kv, cos, sin, slots.masked_fill(~valid, -1).long()
