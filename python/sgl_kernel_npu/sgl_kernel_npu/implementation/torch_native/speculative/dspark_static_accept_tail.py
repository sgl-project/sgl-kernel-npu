"""PyTorch native reference implementation of DSpark static greedy verify accept tail."""

from __future__ import annotations

from typing import Optional

import torch


def _simulated_bonus_select_partials(
    *, part_val: torch.Tensor, part_idx: torch.Tensor, vocab: int
) -> torch.Tensor:
    """Select the largest value per row, breaking ties to the lowest token index."""
    top = part_val.max(dim=1, keepdim=True).values
    part_idx_i64 = part_idx.to(torch.int64)
    sentinel = torch.full_like(part_idx_i64, vocab)
    return torch.where(part_val == top, part_idx_i64, sentinel).min(dim=1).values


def _validate_relay_inputs(
    *,
    bs: int,
    req_pool_indices: Optional[torch.Tensor],
    future_seq_lens_out: Optional[torch.Tensor],
    future_tokens_out: Optional[torch.Tensor],
) -> None:
    relay = (req_pool_indices, future_seq_lens_out, future_tokens_out)
    if any(t is not None for t in relay):
        if not all(t is not None for t in relay):
            raise ValueError(
                "request indices and both future relay outputs are required"
            )
        if not all(t.ndim == 1 and t.is_contiguous() for t in relay):
            raise ValueError("future relay tensors must be contiguous vectors")
        if req_pool_indices.numel() < bs:
            raise ValueError("request indices must cover every candidate row")


def dspark_static_accept_tail(
    *,
    candidates: torch.Tensor,
    target_predict: torch.Tensor,
    seq_lens: torch.Tensor,
    verify_lens: torch.Tensor,
    gate: torch.Tensor,
    correct_len_out: torch.Tensor,
    bonus_out: torch.Tensor,
    cap_trim_lens_out: torch.Tensor,
    commit_lens_out: torch.Tensor,
    new_seq_lens_out: torch.Tensor,
    out_tokens_out: torch.Tensor,
    simulated_correct_len: Optional[torch.Tensor] = None,
    bonus_parts: Optional[tuple[torch.Tensor, torch.Tensor, int]] = None,
    gated_commit_lens_out: Optional[torch.Tensor] = None,
    block_accept_lens_out: Optional[torch.Tensor] = None,
    req_pool_indices: Optional[torch.Tensor] = None,
    future_seq_lens_out: Optional[torch.Tensor] = None,
    future_tokens_out: Optional[torch.Tensor] = None,
) -> None:
    """Reference: the same outputs from per-row torch ops (CPU or NPU)."""
    if candidates.ndim != 2:
        raise ValueError("candidates must be a 2D tensor of shape [bs, T]")
    bs, T = candidates.shape
    _validate_relay_inputs(
        bs=bs,
        req_pool_indices=req_pool_indices,
        future_seq_lens_out=future_seq_lens_out,
        future_tokens_out=future_tokens_out,
    )
    if bs == 0:
        return
    if T < 1:
        raise ValueError("candidates must have at least 1 column")

    gamma = T - 1
    target = target_predict.view(bs, T)
    matches = (candidates[:, 1:] == target[:, :gamma]).to(torch.int32)
    num_correct = matches.cumprod(dim=1).sum(dim=1).to(torch.int32)
    rows = torch.arange(bs, device=candidates.device)
    if simulated_correct_len is not None:
        correct = simulated_correct_len.repeat(bs).to(torch.int32)
    else:
        correct = num_correct
    if bonus_parts is not None:
        part_val, part_idx, vocab = bonus_parts
        bonus = _simulated_bonus_select_partials(
            part_val=part_val[:bs], part_idx=part_idx[:bs], vocab=vocab
        )
    else:
        bonus = target[rows, correct.long()].to(torch.int64)
    commit = correct + 1
    new_seq = seq_lens[:bs] + commit.to(seq_lens.dtype)
    correct_len_out[:bs].copy_(correct)
    bonus_out[:bs].copy_(bonus)
    cap_trim_lens_out[:bs].zero_()
    commit_lens_out[:bs].copy_(commit)
    new_seq_lens_out[:bs].copy_(new_seq)
    if block_accept_lens_out is not None:
        block_accept_lens_out[:bs].copy_(commit)
    if req_pool_indices is not None:
        slots = req_pool_indices[:bs].long()
        future_seq_lens_out[slots] = new_seq.to(future_seq_lens_out.dtype)
        future_tokens_out[slots] = bonus.to(future_tokens_out.dtype)
    tokens = torch.zeros((bs, T), dtype=torch.int64, device=candidates.device)
    keep = torch.arange(gamma, device=candidates.device)[None, :] < correct[:, None]
    tokens[:, :gamma] = torch.where(keep, candidates[:, 1:].to(torch.int64), 0)
    tokens.scatter_(1, correct.long()[:, None], bonus[:, None])
    out_tokens_out[:bs].copy_(tokens)
    if gated_commit_lens_out is not None:
        gated = torch.minimum(commit, verify_lens[:bs].to(torch.int32)) * gate
        gated_commit_lens_out[:bs].copy_(gated)
