"""PyTorch reference for SSD chunk operator."""

import torch


def _chunk_state_fwd(
    B, x, dt, dA_cumsum, seq_idx=None, states=None, states_in_fp32=True
):
    """Per-chunk states: states[b, c, h] = x^T (B * scale) per head.

    With ``seq_idx`` only tokens belonging to the request owning the chunk
    tail contribute (scale zeroed elsewhere), matching the baseline's
    convention that inter-chunk state passing resolves mixed chunks.
    """
    batch, seqlen, nheads, headdim = x.shape
    _, _, nchunks, chunk_size = dt.shape
    _, _, ngroups, dstate = B.shape
    ratio = nheads // ngroups

    if states is not None:
        out = states
    else:
        out = torch.empty(
            batch,
            nchunks,
            nheads,
            headdim,
            dstate,
            dtype=torch.float32 if states_in_fp32 else B.dtype,
            device=x.device,
        )

    dt_f = dt.float()
    dA_f = dA_cumsum.float()
    x_f = x.float()
    B_f = B.float()

    for b in range(batch):
        for c in range(nchunks):
            lo = c * chunk_size
            limit = min(chunk_size, seqlen - lo)
            hi = lo + limit
            dA_last = dA_f[b, :, c, chunk_size - 1]  # [nheads]
            scale = (
                torch.exp(dA_last[:, None] - dA_f[b, :, c, :limit])
                * dt_f[b, :, c, :limit]
            )  # [nheads, limit]
            if seq_idx is not None:
                seq_last = seq_idx[b, hi - 1].long()
                scale = torch.where(seq_idx[b, lo:hi][None, :] == seq_last, scale, 0.0)
            xk = x_f[b, lo:hi].permute(1, 0, 2)  # [nheads, limit, headdim]
            Bk = (
                B_f[b, lo:hi].repeat_interleave(ratio, dim=1).permute(1, 0, 2)
            )  # [nheads, limit, dstate]
            # Match the kernel's operand rounding before the dot.
            Bk = (Bk * scale[:, :, None]).to(x.dtype).float()
            out[b, c] = torch.einsum("hlm,hln->hmn", xk, Bk).to(out.dtype)
    return out
