"""Torch-native SSD chunk state / scan oracles (FP32).

Formula translations of the SGLang Triton baseline kernels, vectorized over
heads; batch/chunk loops stay in Python. They mirror the baseline semantics
exactly, including packed-row (``seq_idx``) masking, pseudo chunks
(``chunk_indices``/``chunk_offsets`` with ``initial_states``) and the
``out_x`` pre-gate write. Used as the accuracy oracle for the Triton-Ascend
implementations.
"""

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
        if not 0 <= start < end <= total_seqlen:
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
