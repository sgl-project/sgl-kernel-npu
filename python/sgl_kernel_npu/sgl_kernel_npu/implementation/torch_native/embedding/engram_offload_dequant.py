"""Independent PyTorch reference for engram_offload_dequant."""

import torch


def engram_offload_dequant(staging, scale, ids, out, *, num_embed):
    # Decode on CPU so this reference does not require NPU FP8 cast support.
    idx = ids.cpu()
    valid = (idx >= 0) & (idx < num_embed)
    # Only transfer the scale rows needed by the batch.
    selected = scale.index_select(0, ids.flatten().clamp(0, num_embed - 1)).cpu()
    powers = torch.exp2(selected.float() - 127)
    codes = staging.cpu().view(torch.float8_e4m3fn).float().reshape(-1, out.shape[-1])
    values = (codes * powers.repeat_interleave(32, dim=1)).reshape(out.shape)
    out.copy_(values.masked_fill(~valid.unsqueeze(-1), 0).bfloat16())
