"""PyTorch native reference for scatter_final_ssm_state."""

import torch


def scatter_final_ssm_state(
    ssm_states: torch.Tensor,
    final_state: torch.Tensor,
    source_indices: torch.Tensor,
) -> torch.Tensor:
    valid_positions = (source_indices >= 0).nonzero(as_tuple=False).flatten()
    if valid_positions.numel() == 0:
        return ssm_states
    slots = source_indices.index_select(0, valid_positions).to(torch.long)
    states = final_state.index_select(0, valid_positions).to(dtype=ssm_states.dtype)
    ssm_states.index_copy_(0, slots, states)
    return ssm_states
