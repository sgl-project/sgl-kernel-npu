"""Independent PyTorch reference for ReLU-squared activation."""

import torch


def relu2(x: torch.Tensor) -> torch.Tensor:
    """Compute in FP32 and cast once to the input dtype.

    This implementation uses only PyTorch operations.
    """
    return torch.relu(x.float()).square().to(x.dtype)
