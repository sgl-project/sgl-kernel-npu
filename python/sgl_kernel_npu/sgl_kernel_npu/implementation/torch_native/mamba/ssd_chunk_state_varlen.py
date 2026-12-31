"""PyTorch reference for SSD chunk operator."""

import torch


def chunk_state_varlen(
    B, x, dt, dA_cumsum, cu_seqlens, chunk_states, initial_states=None
):
    """Final per-request states of a packed varlen batch.

    Inputs are packed: x [total, nheads, headdim], B [total, ngroups,
    dstate], dt/dA_cumsum [nheads, nchunks, chunk_size], chunk_states
    [nchunks, nheads, headdim, dstate]. The tail chunk of each request
    contributes x^T (B * scale); the boundary state is chunk_states[c] (or
    the request's initial state when the request starts inside chunk c),
    decayed to the request end.
    """
    total_seqlen, nheads, headdim = x.shape
    _, nchunks, chunk_size = dt.shape
    _, ngroups, dstate = B.shape
    batch = cu_seqlens.shape[0] - 1
    ratio = nheads // ngroups
    cu = cu_seqlens.long().cpu()

    dt_f = dt.float()
    dA_f = dA_cumsum.float()
    x_f = x.float()
    B_f = B.float()
    cs_f = chunk_states.float()

    states = torch.empty(
        batch,
        nheads,
        headdim,
        dstate,
        dtype=chunk_states.dtype,
        device=x.device,
    )

    if states.numel() == 0:
        return states

    for r in range(batch):
        start, end = int(cu[r]), int(cu[r + 1])
        if start >= end:
            states[r].zero_()
            continue
        c = (end - 1) // chunk_size
        pos_end = end - c * chunk_size  # exclusive position inside chunk c
        pos_start = max(start - c * chunk_size, 0)
        dA_last = dA_f[:, c, pos_end - 1]  # [nheads]
        acc = torch.zeros(nheads, headdim, dstate, dtype=torch.float32, device=x.device)
        lo, hi = c * chunk_size + pos_start, c * chunk_size + pos_end
        scale = (
            torch.exp(dA_last[:, None] - dA_f[:, c, pos_start:pos_end])
            * dt_f[:, c, pos_start:pos_end]
        )  # [nheads, limit]
        xk = x_f[lo:hi].permute(1, 0, 2)  # [nheads, limit, headdim]
        Bk = (
            B_f[lo:hi].repeat_interleave(ratio, dim=1).permute(1, 0, 2)
        )  # [nheads, limit, dstate]
        Bk = (Bk * scale[:, :, None]).to(x.dtype).float()
        acc += torch.einsum("hlm,hln->hmn", xk, Bk)
        # Carry the chunk-entry state or use the request's initial state.
        if start < c * chunk_size:
            acc += cs_f[c] * torch.exp(dA_last)[:, None, None]
        elif initial_states is not None:
            if start > c * chunk_size:
                boundary = dA_f[:, c, start - c * chunk_size - 1]  # [nheads]
            else:
                boundary = torch.zeros_like(dA_last)
            acc += (
                initial_states[r].float() * torch.exp(dA_last - boundary)[:, None, None]
            )
        states[r] = acc.to(states.dtype)
    return states
