"""Independent PyTorch row-wise sigmoid gating reference."""

import torch


def fused_sigmoid_mul_broadcast(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Use a column gate explicitly: a one-dimensional gate is per row."""
    gate = gate.reshape(x.shape[0], 1)
    return (x.float() * torch.sigmoid(gate.float())).to(x.dtype)


def fused_gate_sigmoid_mul_add(
    hidden_states: torch.Tensor,
    gate_weight: torch.Tensor,
    shared_output: torch.Tensor,
    final_hidden_states: torch.Tensor,
) -> None:
    """Reference in-place final_hidden_states += shared_output * sigmoid(hidden_states @ gate_weight)."""
    gate = torch.matmul(
        hidden_states.float(), gate_weight.reshape(-1, 1).float()
    )
    out = final_hidden_states.float() + shared_output.float() * torch.sigmoid(gate)
    final_hidden_states.copy_(out.to(final_hidden_states.dtype))
