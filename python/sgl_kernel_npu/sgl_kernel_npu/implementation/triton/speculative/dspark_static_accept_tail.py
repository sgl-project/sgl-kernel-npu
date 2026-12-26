"""Triton implementation of DSpark static greedy verify accept tail."""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _static_accept_tail_kernel(
    candidates_ptr,
    target_ptr,
    seq_lens_ptr,
    verify_lens_ptr,
    gate_ptr,
    sim_ptr,
    part_val_ptr,
    part_idx_ptr,
    correct_out_ptr,
    bonus_out_ptr,
    cap_trim_out_ptr,
    commit_out_ptr,
    new_seq_out_ptr,
    out_tokens_ptr,
    gated_out_ptr,
    block_accept_out_ptr,
    req_slots_ptr,
    future_seq_ptr,
    future_tokens_ptr,
    cand_stride,
    out_tokens_stride,
    vocab,
    T: tl.constexpr,
    BLOCK_T: tl.constexpr,
    NSPLIT: tl.constexpr,
    HAS_SIM: tl.constexpr,
    HAS_PARTS: tl.constexpr,
    NEED_TARGET: tl.constexpr,
    HAS_GATED: tl.constexpr,
    HAS_BLOCK_ACCEPT: tl.constexpr,
    HAS_RELAY: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_T)
    in_t = offs < T
    gamma = T - 1
    in_draft = offs < gamma
    drafts = tl.load(
        candidates_ptr + row * cand_stride + 1 + offs, mask=in_draft, other=-1
    )
    if NEED_TARGET:
        targets = tl.load(target_ptr + row * T + offs, mask=in_draft, other=-2)
        eq = (drafts == targets) & in_draft
        num_correct = tl.min(tl.where(eq, BLOCK_T, offs), 0)
    if HAS_SIM:
        correct = tl.load(sim_ptr).to(tl.int32)
    else:
        correct = num_correct.to(tl.int32)
    if HAS_PARTS:
        # Reduce per-split simulated bonus maxima, breaking ties to the lowest index.
        s = tl.arange(0, NSPLIT)
        val = tl.load(part_val_ptr + row * NSPLIT + s)
        idx = tl.load(part_idx_ptr + row * NSPLIT + s)
        top = tl.max(val, axis=0)
        bonus = tl.min(tl.where(val == top, idx, vocab), axis=0).to(tl.int64)
    else:
        bonus = tl.load(target_ptr + row * T + correct).to(tl.int64)
    commit = correct + 1
    new_seq = tl.load(seq_lens_ptr + row) + commit
    tl.store(correct_out_ptr + row, correct)
    tl.store(bonus_out_ptr + row, bonus)
    tl.store(cap_trim_out_ptr + row, 0)
    tl.store(commit_out_ptr + row, commit)
    tl.store(new_seq_out_ptr + row, new_seq)
    if HAS_BLOCK_ACCEPT:
        # Static verify does not cap-trim; block length equals commit length.
        tl.store(block_accept_out_ptr + row, commit)
    if HAS_RELAY:
        slot = tl.load(req_slots_ptr + row).to(tl.int64)
        tl.store(future_seq_ptr + slot, new_seq)
        tl.store(future_tokens_ptr + slot, bonus)
    token = tl.where(
        offs == correct, bonus, tl.where(offs < correct, drafts.to(tl.int64), 0)
    )
    tl.store(out_tokens_ptr + row * out_tokens_stride + offs, token, mask=in_t)
    if HAS_GATED:
        verify_len = tl.load(verify_lens_ptr + row)
        gate = tl.load(gate_ptr)
        gated = tl.minimum(commit, verify_len.to(tl.int32)) * gate
        tl.store(gated_out_ptr + row, gated)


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
    if candidates.stride(1) != 1 or out_tokens_out.stride(1) != 1:
        raise ValueError("candidates and out_tokens_out must have unit inner stride")

    dummy = seq_lens
    sim = simulated_correct_len
    parts = bonus_parts
    gated = gated_commit_lens_out
    _static_accept_tail_kernel[(bs,)](
        candidates,
        target_predict,
        seq_lens,
        verify_lens,
        gate,
        sim if sim is not None else dummy,
        parts[0] if parts is not None else dummy,
        parts[1] if parts is not None else dummy,
        correct_len_out,
        bonus_out,
        cap_trim_lens_out,
        commit_lens_out,
        new_seq_lens_out,
        out_tokens_out,
        gated if gated is not None else dummy,
        block_accept_lens_out if block_accept_lens_out is not None else dummy,
        req_pool_indices if req_pool_indices is not None else dummy,
        future_seq_lens_out if future_seq_lens_out is not None else dummy,
        future_tokens_out if future_tokens_out is not None else dummy,
        candidates.stride(0),
        out_tokens_out.stride(0),
        parts[2] if parts is not None else 0,
        T=T,
        BLOCK_T=triton.next_power_of_2(T),
        NSPLIT=parts[0].shape[1] if parts is not None else 1,
        HAS_SIM=sim is not None,
        HAS_PARTS=parts is not None,
        # The argmax ids only decide a length or bonus nothing else supplies.
        NEED_TARGET=sim is None or parts is None,
        HAS_GATED=gated is not None,
        HAS_BLOCK_ACCEPT=block_accept_lens_out is not None,
        HAS_RELAY=req_pool_indices is not None,
        num_warps=4,
    )
