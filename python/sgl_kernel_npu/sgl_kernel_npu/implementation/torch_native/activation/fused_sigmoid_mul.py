"""Independent PyTorch reference for same-shape sigmoid gating."""

import torch


def fused_sigmoid_mul(
    x: torch.Tensor, gate: torch.Tensor, *, round_sigmoid: bool = False
) -> torch.Tensor:
    """Compute in FP32 and cast once to the input dtype.

    When ``round_sigmoid`` is true, the FP32 sigmoid is rounded to
    ``gate.dtype`` before converting it back to FP32 for the multiply,
    matching the CUDA ROUND_SIGMOID option.
    This implementation uses only PyTorch operations.
    """
    sig = torch.sigmoid(gate.float())
    if round_sigmoid:
        sig = sig.to(gate.dtype).to(torch.float32)
    return (x.float() * sig).to(x.dtype)
