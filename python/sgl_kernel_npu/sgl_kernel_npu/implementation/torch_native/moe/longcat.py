import torch
import torch.nn.functional as F


def inverse(ids):
    rows = torch.arange(16, device=ids.device, dtype=torch.int32)[:, None]
    return torch.where((ids >= 0) & (ids < 10), ids.int() * 16 + rows, 160).flatten()


def fixed_swi(h):
    gate, up = h.view(16, 10, 4096).transpose(0, 1).float().chunk(2, dim=-1)
    x = (F.silu(gate) * up).bfloat16().float().reshape(160, 16, 128)
    scale = x.abs().amax(-1) / 448.0
    y = x / scale.masked_fill(scale == 0, 1).unsqueeze(-1)
    return y.reshape(160, 2048).to(torch.float8_e4m3fn), scale
