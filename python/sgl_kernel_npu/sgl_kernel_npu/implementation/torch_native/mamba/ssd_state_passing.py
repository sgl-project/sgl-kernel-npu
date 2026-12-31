"""PyTorch reference for SSD preprocessing operator."""

import torch


def state_passing(
    states, dA_cumsum, initial_states, seq_idx, chunk_size, out_dtype, is_cont_batched
):
    batch, nchunks, nheads, dim = states.shape
    out = torch.empty_like(states, dtype=out_dtype or states.dtype)
    packed_warm = is_cont_batched and initial_states is not None
    prev_id = states.new_zeros(batch, dtype=torch.long)
    if initial_states is None:
        current = states.new_zeros((batch, nheads, dim), dtype=torch.float32)
    elif packed_warm:
        if nchunks:
            prev_id = seq_idx[:, 0].long()
        current = initial_states[prev_id].float()
    else:
        current = initial_states.float()

    for chunk in range(nchunks):
        out[:, chunk] = current
        decay = dA_cumsum[:, :, chunk, -1].float()
        if seq_idx is not None:
            ids = seq_idx[:, chunk * chunk_size : (chunk + 1) * chunk_size]
            tail_id = ids[:, -1].long()
            switched = tail_id != prev_id
            if packed_warm:
                current = torch.where(
                    switched[:, None, None], initial_states[tail_id].float(), current
                )
                # Count earlier tokens to derive the offset independently.
                offset = (ids != tail_id[:, None]).sum(dim=-1, dtype=torch.long)
                index = (offset - 1).clamp_min(0)[:, None, None].expand(-1, nheads, 1)
                before = dA_cumsum[:, :, chunk].gather(-1, index).squeeze(-1)
                decay = decay - torch.where(
                    (switched & (offset > 0))[:, None], before.float(), 0.0
                )
            elif initial_states is None:
                current = torch.where(switched[:, None, None], 0.0, current)
            prev_id = tail_id
        current = torch.exp(decay)[..., None] * current + states[:, chunk].float()
    return out, current
