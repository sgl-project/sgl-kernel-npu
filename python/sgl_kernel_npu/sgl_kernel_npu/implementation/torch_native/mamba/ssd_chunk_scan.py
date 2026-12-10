"""PyTorch reference for SSD chunk operator."""

import torch


def _chunk_scan_fwd(
    cb,
    x,
    dt,
    dA_cumsum,
    C,
    states,
    D=None,
    z=None,
    seq_idx=None,
    chunk_indices=None,
    chunk_offsets=None,
    initial_states=None,
    out=None,
):
    """Chunked scan: inter-chunk (C @ prev_state) plus intra-chunk (cb @ x).

    Mirrors the SGLang Triton baseline kernel at full-chunk granularity:
    ``seq_idx`` zeroes cross-request rows (or swaps in initial states with
    pseudo chunks), the causal cb block is scaled by exp(dA_m - dA_k) * dt_k
    and the optional D residual and z gate are applied in the baseline's
    order (out_x stores the pre-gate accumulator).
    """
    batch, seqlen, nheads, headdim = x.shape
    _, _, nchunks, chunk_size = dt.shape
    _, _, ngroups, dstate = C.shape
    ratio = nheads // ngroups

    cb_f = cb.float()
    x_f = x.float()
    C_f = C.float()
    dt_f = dt.float()
    dA_f = dA_cumsum.float()
    states_f = states.float()
    D_f = D.float() if D is not None else None

    out_x = torch.empty_like(x) if z is not None else None

    warm = initial_states is not None
    if warm:
        pseudo = [
            (0, pc, c_idx, c_off)
            for pc, (c_idx, c_off) in enumerate(
                zip(chunk_indices.tolist(), chunk_offsets.tolist(), strict=True)
            )
        ]
    else:
        pseudo = [(b, c, c, 0) for b in range(batch) for c in range(nchunks)]

    for b, pc, c_idx, c_off in pseudo:
        limit = min(chunk_size, seqlen - c_idx * chunk_size)
        start = c_idx * chunk_size + c_off
        seq_idx_prev = 0
        if seq_idx is not None and c_idx > 0:
            seq_idx_prev = int(seq_idx[b, c_idx * chunk_size - 1])

        prev = states_f[b, c_idx]
        boundary = 0.0
        if warm:
            if pc + 1 < len(pseudo):
                _, _, next_chunk, next_offset = pseudo[pc + 1]
                if c_idx == next_chunk:
                    limit = min(next_offset, limit)
            seq_id = int(seq_idx[b, start])
            if c_off > 0 or seq_id != seq_idx_prev:
                prev = initial_states[seq_id].float()
                if c_off > 0:
                    boundary = dA_f[b, :, c_idx, c_off - 1, None]

        m_abs = c_off + torch.arange(chunk_size, device=x.device)
        valid_m = m_abs < limit
        dA_cs_m = torch.where(
            m_abs < chunk_size,
            dA_f[b, :, c_idx].gather(
                1, m_abs.clamp_max(chunk_size - 1).expand(nheads, chunk_size)
            ),
            torch.zeros(nheads, chunk_size, dtype=torch.float32, device=x.device),
        )  # [nheads, chunk_size]

        if warm:
            scale_m = torch.where(
                valid_m[None, :],
                torch.exp(dA_cs_m - boundary),
                torch.zeros_like(dA_cs_m),
            )
        elif seq_idx is not None:
            seq_idx_m = seq_idx[
                b, (c_idx * chunk_size + m_abs).clamp_max(seqlen - 1)
            ].long()
            scale_m = (seq_idx_m == seq_idx_prev).float()[None, :] * torch.exp(dA_cs_m)
        else:
            scale_m = torch.exp(dA_cs_m)

        # Match the kernel's rounding of the previous state.
        C_rows = C_f[b, (c_idx * chunk_size + m_abs).clamp_max(seqlen - 1)]
        C_h = C_rows.repeat_interleave(ratio, dim=1)  # [chunk, nheads, dstate]
        C_masked = torch.where(valid_m[:, None, None], C_h, torch.zeros_like(C_h))
        acc = (
            torch.einsum("mhj,hnj->mhn", C_masked, prev.to(C.dtype).float())
            * scale_m.permute(1, 0)[:, :, None]
        )

        k_abs = m_abs
        valid_k = k_abs < limit
        m_idx = m_abs.clamp_max(chunk_size - 1)
        k_idx = k_abs.clamp_max(chunk_size - 1)
        cb_blk = cb_f[b, c_idx]  # [ngroups, chunk, chunk] (physical block)
        cb_h = cb_blk.repeat_interleave(ratio, dim=0)  # [nheads, chunk, chunk]
        cb_sel = cb_h.index_select(1, m_idx).index_select(2, k_idx)
        dA_cs_k = dA_f[b, :, c_idx].gather(
            1, k_idx.view(1, -1).expand(nheads, chunk_size)
        )
        decay = torch.exp(dA_cs_m[:, :, None] - dA_cs_k[:, None, :])  # [h, m, k]
        dt_k = (
            dt_f[b, :, c_idx]
            .gather(1, k_idx.view(1, -1).expand(nheads, chunk_size))
            .float()
        )
        cb_scaled = cb_sel * decay * dt_k[:, None, :]
        causal = m_abs[:, None] >= k_abs[None, :]
        cb_scaled = torch.where(
            causal[None, :, :] & valid_m[None, :, None] & valid_k[None, None, :],
            cb_scaled,
            torch.zeros_like(cb_scaled),
        )
        cb_scaled = cb_scaled.to(x.dtype).float()
        x_rows = x_f[b, (c_idx * chunk_size + k_abs).clamp_max(seqlen - 1)]
        x_blk = x_rows.permute(1, 0, 2)  # [nheads, chunk, headdim]
        acc += torch.einsum("hmk,hkn->mhn", cb_scaled, x_blk)

        if D_f is not None:
            x_m = x_f[b, (c_idx * chunk_size + m_abs).clamp_max(seqlen - 1)]
            if D_f.dim() == 2:
                residual = x_m * D_f[None, :, :]
            else:
                residual = x_m * D_f[None, :, None]
            acc += torch.where(
                valid_m[:, None, None], residual, torch.zeros_like(residual)
            )

        rows = c_idx * chunk_size + m_abs
        keep = valid_m
        if z is not None:
            out_x[b, rows[keep]] = acc[keep].to(out_x.dtype)
        gated = acc
        if z is not None:
            # Clamp masked tail rows before indexing z.
            zf = z[b, rows.clamp_max(seqlen - 1)].float()
            gated = acc * (zf * torch.sigmoid(zf))
        out[b, rows[keep]] = gated[keep].to(out.dtype)
    return out_x
