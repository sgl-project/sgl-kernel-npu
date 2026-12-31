"""Independent PyTorch multimax reference."""

import torch
import torch.nn.functional as F


def multimax(x: torch.Tensor, ranges: torch.Tensor, ts: torch.Tensor) -> torch.Tensor:
    """Eager spelling that rounds every primitive to the dtype of ``x``."""
    out = x.clone()
    out += ts[0] * F.relu(ranges[0] - x)
    out += ts[1] * F.relu(x - ranges[1])
    out += ts[2] * F.relu(ranges[2] - x) ** 2
    out += ts[3] * F.relu(x - ranges[3]) ** 2
    return out
