"""Independent PyTorch references for SSD prefill preprocessing."""

import torch
import torch.nn.functional as F


def chunk_cumsum(dt, A, chunk_size, dt_bias, dt_softplus, dt_limit):
    batch, seqlen, nheads = dt.shape
    nchunks = (seqlen + chunk_size - 1) // chunk_size
    dt = dt.float()
    if dt_bias is not None:
        dt = dt + dt_bias.float()
    if dt_softplus:
        dt = F.softplus(dt)
    dt = dt.clamp(*dt_limit)
    dt = F.pad(dt.transpose(1, 2), (0, nchunks * chunk_size - seqlen))
    dt = dt.reshape(batch, nheads, nchunks, chunk_size)
    return (dt * A.float()[None, :, None, None]).cumsum(-1), dt


def chunk_bmm(a, b, chunk_size, seq_idx, output_dtype):
    batch, seqlen = a.shape[:2]
    nchunks = (seqlen + chunk_size - 1) // chunk_size
    grouped = a.ndim == 4
    if not grouped:
        a = a.unsqueeze(2)
        b = b.unsqueeze(2)
    ngroups, width = a.shape[2:]
    dot_dtype = a.dtype
    if torch.bfloat16 in (a.dtype, b.dtype):
        dot_dtype = torch.bfloat16
    elif torch.float16 in (a.dtype, b.dtype):
        dot_dtype = torch.float16

    pad = nchunks * chunk_size - seqlen
    a_blocks = F.pad(a.to(dot_dtype), (0, 0, 0, 0, 0, pad))
    b_blocks = F.pad(b.to(dot_dtype), (0, 0, 0, 0, 0, pad))
    shape = (batch, nchunks, chunk_size, ngroups, width)
    a_blocks = a_blocks.reshape(shape).transpose(2, 3).float()
    b_blocks = b_blocks.reshape(shape).transpose(2, 3).float()
    out = a_blocks @ b_blocks.transpose(-1, -2)

    if seq_idx is not None:
        seq = F.pad(seq_idx, (0, pad)).reshape(batch, nchunks, chunk_size)
        valid = torch.arange(nchunks * chunk_size, device=a.device) < seqlen
        valid = valid.reshape(nchunks, chunk_size)
        same = (
            (seq[..., :, None] == seq[..., None, :])
            & valid[..., :, None]
            & valid[..., None, :]
        )
        out = out.masked_fill(~same.unsqueeze(2), 0)

    out = out.to(output_dtype or a.dtype)
    return out if grouped else out.squeeze(2)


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
