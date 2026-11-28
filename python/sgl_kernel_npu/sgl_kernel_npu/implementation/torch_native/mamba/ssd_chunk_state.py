"""Torch-native SSD chunk state / scan oracles (FP32).

Formula translations of the SGLang Triton baseline kernels, vectorized over
heads; batch/chunk loops stay in Python. They mirror the baseline semantics
exactly, including packed-row (``seq_idx``) masking, pseudo chunks
(``chunk_indices``/``chunk_offsets`` with ``initial_states``) and the
``out_x`` pre-gate write. Used as the accuracy oracle for the Triton-Ascend
implementations.
"""

import torch

from ...ssd_metadata import packed_request_start_rows


def _softplus(dt):
    return torch.where(dt <= 20.0, torch.log(torch.exp(dt) + 1), dt)


def _chunk_cumsum(
    dt,
    A,
    chunk_size,
    dt_bias=None,
    dt_softplus=False,
    dt_limit=(0.0, float("inf")),
):
    """dt preprocessing and dA cumsum per chunk (FP32), baseline convention.

    dt [batch, seqlen, nheads] -> dt_out/dA_cumsum
    [batch, nheads, nchunks, chunk_size]. Applies the baseline's
    softplus branch and the [dt_min, dt_max] clamp before the cumsum;
    positions past seqlen stay zero.
    """
    batch, seqlen, nheads = dt.shape
    nchunks = (seqlen + chunk_size - 1) // chunk_size
    dtf = dt.float()
    if dt_bias is not None:
        dtf = dtf + dt_bias.float()
    if dt_softplus:
        dtf = _softplus(dtf)
    dtf = torch.clamp(dtf, min=dt_limit[0], max=dt_limit[1])
    dt_pad = torch.zeros(
        batch, nchunks * chunk_size, nheads, dtype=torch.float32, device=dt.device
    )
    dt_pad[:, :seqlen] = dtf
    dt_out = dt_pad.view(batch, nchunks, chunk_size, nheads).permute(0, 3, 1, 2)
    dA = dt_out * A.float().view(1, nheads, 1, 1)
    dA_cumsum = dA.cumsum(dim=-1)
    return dA_cumsum.contiguous(), dt_out.contiguous()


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
                scale = scale * (seq_idx[b, lo:hi].long() == seq_last).float()[None, :]
            xk = x_f[b, lo:hi].permute(1, 0, 2)  # [nheads, limit, headdim]
            Bk = (
                B_f[b, lo:hi].repeat_interleave(ratio, dim=1).permute(1, 0, 2)
            )  # [nheads, limit, dstate]
            # The Triton baseline casts the scaled B operand to x's dtype
            # before the dot (BF16 tensor-core path); mirror it so the
            # oracle tracks the same rounding, not a stricter FP32 einsum.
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
        # Tail contribution of chunk c restricted to this request.
        lo, hi = c * chunk_size + pos_start, c * chunk_size + pos_end
        scale = (
            torch.exp(dA_last[:, None] - dA_f[:, c, pos_start:pos_end])
            * dt_f[:, c, pos_start:pos_end]
        )  # [nheads, limit]
        xk = x_f[lo:hi].permute(1, 0, 2)  # [nheads, limit, headdim]
        Bk = (
            B_f[lo:hi].repeat_interleave(ratio, dim=1).permute(1, 0, 2)
        )  # [nheads, limit, dstate]
        # Mirror the Triton baseline's operand cast (BF16 dot path).
        Bk = (Bk * scale[:, :, None]).to(x.dtype).float()
        acc += torch.einsum("hlm,hln->hmn", xk, Bk)
        # Boundary state: previous chunk state, or the request's initial
        # state when the request starts inside chunk c.
        if start < c * chunk_size:
            acc += cs_f[c].float() * torch.exp(dA_last)[:, None, None]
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
    cu_seqlens=None,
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
    packed_bounds = batch == 1 and chunk_offsets is not None and cu_seqlens is not None
    request_rows = packed_request_start_rows(cu_seqlens) if packed_bounds else None
    if warm or packed_bounds:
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
        if seq_idx is not None and c_idx > 0 and request_rows is None:
            seq_idx_prev = int(seq_idx[b, c_idx * chunk_size - 1])

        prev = states_f[b, c_idx]
        boundary = 0.0
        if warm or packed_bounds:
            if pc + 1 < len(pseudo):
                _, _, next_chunk, next_offset = pseudo[pc + 1]
                if c_idx == next_chunk:
                    limit = min(next_offset, limit)
            if request_rows is not None:
                request_row = request_rows.get(start)
            else:
                seq_id = int(seq_idx[b, start])
                request_row = seq_id if c_off > 0 or seq_id != seq_idx_prev else None
            if request_row is not None:
                prev = initial_states[request_row].float() if warm else None
                if warm and c_off > 0:
                    boundary = dA_f[b, :, c_idx, c_off - 1, None]

        # M rows of this (pseudo) chunk, absolute positions inside the
        # physical chunk.
        m_abs = c_off + torch.arange(chunk_size, device=x.device)
        valid_m = m_abs < limit
        dA_cs_m = torch.where(
            m_abs < chunk_size,
            dA_f[b, :, c_idx].gather(
                1, m_abs.clamp_max(chunk_size - 1).expand(nheads, chunk_size)
            ),
            torch.zeros(nheads, chunk_size, dtype=torch.float32, device=x.device),
        )  # [nheads, chunk_size]

        if warm or packed_bounds:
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

        # Inter-chunk: C @ prev_states. The Triton baseline casts prev to
        # C's dtype before the dot; mirror the rounding. C rows follow the
        # absolute M positions (c_off included), not block-local offsets.
        if prev is None:
            acc = x_f.new_zeros((chunk_size, nheads, headdim))
        else:
            C_rows = C_f[b, (c_idx * chunk_size + m_abs).clamp_max(seqlen - 1)]
            C_h = C_rows.repeat_interleave(ratio, dim=1)  # [chunk, nheads, dstate]
            C_masked = torch.where(valid_m[:, None, None], C_h, torch.zeros_like(C_h))
            acc = (
                torch.einsum("mhj,hnj->mhn", C_masked, prev.to(C.dtype).float())
                * scale_m.permute(1, 0)[:, :, None]
            )

        # Intra-chunk: causal cb @ x. cb/dA/dt are indexed by the absolute
        # M/K positions inside the physical chunk (c_off included).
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
        # Mirror the Triton baseline's cb cast to x's dtype before the dot.
        cb_scaled = cb_scaled.to(x.dtype).float()
        # x rows follow the absolute K positions (c_off included).
        x_rows = x_f[b, (c_idx * chunk_size + k_abs).clamp_max(seqlen - 1)]
        x_blk = x_rows.permute(1, 0, 2)  # [nheads, chunk, headdim]
        acc += torch.einsum("hmk,hkn->mhn", cb_scaled, x_blk)

        # D residual.
        if D_f is not None:
            x_m = x_f[b, (c_idx * chunk_size + m_abs).clamp_max(seqlen - 1)]
            if D_f.dim() == 2:
                residual = x_m * D_f[None, :, :]
            else:
                residual = x_m * D_f[None, :, None]
            acc += torch.where(
                valid_m[:, None, None], residual, torch.zeros_like(residual)
            )

        # Write pre-gate out_x, then apply the z gate.
        rows = c_idx * chunk_size + m_abs
        keep = valid_m
        if z is not None:
            out_x[b, rows[keep]] = acc[keep].to(out_x.dtype)
        gated = acc
        if z is not None:
            # Clamp so block-local rows past seqlen (masked-out rows of
            # a short tail chunk) never index out of bounds on NPU.
            zf = z[b, rows.clamp_max(seqlen - 1)].float()
            gated = acc * (zf * torch.sigmoid(zf))
        out[b, rows[keep]] = gated[keep].to(out.dtype)
    return out_x
