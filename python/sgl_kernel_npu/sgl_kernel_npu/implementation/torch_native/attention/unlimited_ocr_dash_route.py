"""Ascend NPU fallbacks for the Unlimited-OCR-2 DASH routing operators."""

from __future__ import annotations

import torch

# Finite sentinels matching the training route.
SCORE_NEG = -1.0e9
ENTMAX_NEG = -1.0e4
ACT_CLAMP = 1.0e4


def _torch_entmax15(x: torch.Tensor) -> torch.Tensor:
    """1.5-entmax over the last axis (torch twin of the Triton bisection)."""
    m = x.max(dim=-1, keepdim=True).values
    y = (x - m) / 2
    ys, _ = torch.sort(y, dim=-1, descending=True)
    n = ys.shape[-1]
    rho = torch.arange(1, n + 1, device=x.device, dtype=x.dtype)
    mean = ys.cumsum(-1) / rho
    mean_sq = (ys * ys).cumsum(-1) / rho
    ss = rho * (mean_sq - mean * mean)
    delta = torch.clamp((1 - ss) / rho, min=0)
    tau = mean - torch.sqrt(delta)
    support = (tau <= ys).sum(-1, keepdim=True).clamp(min=1)
    tau_star = tau.gather(-1, support - 1)
    return torch.clamp(y - tau_star, min=0) ** 2


def _torch_entmax15_sorted(x: torch.Tensor) -> torch.Tensor:
    """1.5-entmax over descending-sorted rows (a topk output)."""
    m = x[..., :1]
    y = (x - m) * 0.5
    n = y.shape[-1]
    rho = torch.arange(1, n + 1, device=x.device, dtype=x.dtype)
    mean = y.cumsum(-1) / rho
    mean_sq = (y * y).cumsum(-1) / rho
    ss = rho * (mean_sq - mean * mean)
    delta = torch.clamp((1 - ss) / rho, min=0)
    tau = mean - torch.sqrt(delta)
    support = (tau <= y).sum(-1, keepdim=True).clamp(min=1)
    tau_star = tau.gather(-1, support - 1)
    return torch.clamp(y - tau_star, min=0) ** 2


def _topk_candidates(
    x: torch.Tensor, cand: torch.Tensor, m_eff: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Top-k values/indices with duplicate indices neutralized.

    Ascend topk may return the same sentinel index more than once when few
    blocks are candidates. Keep each index once and require the gathered value
    to match the candidate's score, so invalid padding slots stay invalid.
    """
    xv, xi = x.topk(m_eff, dim=-1)
    is_cand = cand.gather(1, xi) & (x.gather(1, xi) == xv)
    rank = torch.arange(m_eff, device=x.device)
    dup = (xi[:, :, None] == xi[:, None, :]) & (
        rank[None, :, None] > rank[None, None, :]
    )
    return xv, xi, is_cand & ~dup.any(dim=-1)


def dash_route_entmax(
    *,
    rows: int,
    scores: torch.Tensor,
    img,
    has_img: bool,
    base,
    out_idx: torch.Tensor,
    out_bias: torch.Tensor,
    W: int,
    idx_scale: float,
    prior_floor: float,
    sigma: float,
    budget: int,
    M: int,
    block_w: int,
    has_win: bool,
    rel: bool,
) -> None:
    """Torch route: top-M candidates, entmax over those M, top-K, centered bias."""
    n_rows = rows
    dev = scores.device
    n = min(int(block_w), int(scores.shape[1]))
    if (
        not has_win
        and not rel
        and n <= W
        and n <= scores.shape[1]
        and (img is None or img.shape[1] >= n)
    ):
        # The decode scan indexes columns directly: the gather and the validity
        # mask of the general path are identities, and the candidate scale can
        # be applied to the top-M values instead of every column.
        s = scores[:n_rows, :n]
        cand = s > (SCORE_NEG * 0.5)
        if has_img and img is not None:
            cand_img = cand & img[:n_rows, :n].to(torch.bool)
            empty = ~cand_img.any(dim=-1, keepdim=True)
            cand = torch.where(empty, cand, cand_img)
        x = torch.where(cand, s, torch.full_like(s, ENTMAX_NEG))
        x = torch.nan_to_num(x, nan=ENTMAX_NEG, posinf=ENTMAX_NEG, neginf=ENTMAX_NEG)
        K = max(1, min(int(budget), M, n))
        M_eff = max(1, min(M, n))
        xv, xi, is_cand = _topk_candidates(x, cand, M_eff)
        prior = _torch_entmax15_sorted(xv * idx_scale)
        rank_ok = torch.arange(M_eff, device=dev)[None, :] < K
        keep = is_cand & rank_ok

        idx = torch.where(keep, xi, torch.full_like(xi, -1))
        logp = torch.log(prior.clamp_min(prior_floor))
        cnt = keep.sum(dim=-1, keepdim=True).clamp(min=1)
        mu = (
            torch.where(keep, logp, torch.zeros_like(logp)).sum(dim=-1, keepdim=True)
            / cnt
        )
        bias = torch.where(keep, (logp - mu) * (1.0 / sigma), torch.zeros_like(logp))

        out_idx[:n_rows].fill_(-1)
        out_idx[:n_rows, :M_eff] = idx.to(out_idx.dtype)
        out_bias[:n_rows].zero_()
        out_bias[:n_rows, :M_eff] = bias.to(out_bias.dtype)
        return

    cols = torch.arange(n, device=dev)
    if has_win:
        off = base[:n_rows].to(torch.long)[:, None] + cols[None, :]
    else:
        off = cols[None, :].expand(n_rows, n)
    score_cols = cols[None, :].expand(n_rows, n) if rel else off
    scat = score_cols.clamp(min=0, max=scores.shape[1] - 1)

    valid = (off < W) & (score_cols >= 0) & (score_cols < scores.shape[1])
    s = scores[:n_rows].gather(1, scat)
    s = torch.where(valid, s, torch.full_like(s, SCORE_NEG))
    cand = s > (SCORE_NEG * 0.5)
    if has_img and img is not None:
        imgv = (
            img[:n_rows]
            .gather(1, off.clamp(min=0, max=img.shape[1] - 1))
            .to(torch.bool)
        )
        cand_img = cand & imgv
        empty = ~cand_img.any(dim=-1, keepdim=True)
        cand = torch.where(empty, cand, cand_img)

    x = torch.where(cand, s * idx_scale, torch.full_like(s, ENTMAX_NEG))
    x = torch.nan_to_num(x, nan=ENTMAX_NEG, posinf=ENTMAX_NEG, neginf=ENTMAX_NEG)

    K = max(1, min(int(budget), M, n))
    M_eff = max(1, min(M, n))
    xv, xi, is_cand = _topk_candidates(x, cand, M_eff)
    prior = _torch_entmax15(xv)
    rank_ok = torch.arange(M_eff, device=dev)[None, :] < K
    keep = is_cand & rank_ok

    idx = torch.where(keep, off.gather(1, xi), torch.full_like(xi, -1))
    logp = torch.log(prior.clamp_min(prior_floor))
    cnt = keep.sum(dim=-1, keepdim=True).clamp(min=1)
    mu = torch.where(keep, logp, torch.zeros_like(logp)).sum(dim=-1, keepdim=True) / cnt
    bias = torch.where(keep, (logp - mu) * (1.0 / sigma), torch.zeros_like(logp))

    out_idx[:n_rows].fill_(-1)
    out_idx[:n_rows, :M_eff] = idx.to(out_idx.dtype)
    out_bias[:n_rows].zero_()
    out_bias[:n_rows, :M_eff] = bias.to(out_bias.dtype)


def _prefill_remote_width(
    r: int,
    hi: int,
    *,
    W: int,
    cu_seqlens_q_host: list[int],
    context_lens_host: list[int],
    seq_lens_host: list[int],
    block_size: int,
    local_blocks: int,
) -> int:
    """Causal remote width needed by one request through row ``hi - 1``."""
    q_last = context_lens_host[r] + hi - 1 - cu_seqlens_q_host[r]
    remote_hi = min(
        W - 1,
        (seq_lens_host[r] - 1) // block_size,
        q_last // block_size - local_blocks,
    )
    return max(0, remote_hi + 1)


def dash_prefill_scores(
    *,
    idx_q: torch.Tensor,
    k_bar: torch.Tensor,
    block_table: torch.Tensor,
    req: torch.Tensor,
    keep: torch.Tensor,
    out: torch.Tensor,
    off: int,
    n: int,
    W: int,
    inv_sqrt_d: float,
    cu_seqlens_q_host: list[int],
    context_lens_host: list[int] | None = None,
    seq_lens_host: list[int] | None = None,
    block_size: int,
    local_blocks: int,
) -> None:
    """Score pass as one [rows, d] x [d, W] matmul per request.

    The per-query vector dot in ``_score_prefill_kernel`` leaves the cube idle;
    rows are contiguous per request, so the same scores are a small GEMM. The
    causal-remote and live-length mask still applies per (query, block).
    """
    for r in range(len(cu_seqlens_q_host) - 1):
        lo = max(off, cu_seqlens_q_host[r])
        hi = min(off + n, cu_seqlens_q_host[r + 1])
        if hi <= lo:
            continue
        w_r = W
        if context_lens_host is not None and seq_lens_host is not None:
            # Only the last query in this request/chunk can widen the causal
            # remote bound. Prefix tokens still count: cropping to extend_len
            # would incorrectly discard valid image and lookahead blocks.
            w_r = _prefill_remote_width(
                r,
                hi,
                W=W,
                cu_seqlens_q_host=cu_seqlens_q_host,
                context_lens_host=context_lens_host,
                seq_lens_host=seq_lens_host,
                block_size=block_size,
                local_blocks=local_blocks,
            )
        if w_r > 0:
            pages = block_table[r, :w_r].to(torch.int64)
            kb = k_bar.index_select(0, pages)
            s = torch.matmul(idx_q[lo:hi].float(), kb.t()) * inv_sqrt_d
            s.clamp_(min=-ACT_CLAMP, max=ACT_CLAMP)
            out[lo - off : hi - off, :w_r].copy_(s)
    out.masked_fill_(~keep[off : off + n], SCORE_NEG)


def dash_prefill_score_geometry(
    *,
    row2req: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    context_lens: torch.Tensor,
    seq_lens: torch.Tensor,
    W: int,
    block_size: int,
    local_blocks: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row score geometry, identical for every DASH layer of one step.

    ``req`` maps a token row to its request; ``keep`` masks block columns that
    are causal-remote and still inside the request's live length. Both depend
    only on batch geometry, so the backend builds them once per prefill step.
    """
    dev = row2req.device
    rows = torch.arange(int(row2req.shape[0]), device=dev, dtype=torch.int64)
    req = row2req.to(torch.int64)
    cu = cu_seqlens_q.to(torch.int64)
    ctx = context_lens.to(torch.int64)
    seq = seq_lens.to(torch.int64)
    q_blk = (ctx[req] + (rows - cu[req])) // block_size
    col = torch.arange(W, device=dev, dtype=torch.int64)
    keep = (col[None, :] <= (q_blk - local_blocks)[:, None]) & (
        col[None, :] * block_size < seq[req][:, None]
    )
    return req, keep
