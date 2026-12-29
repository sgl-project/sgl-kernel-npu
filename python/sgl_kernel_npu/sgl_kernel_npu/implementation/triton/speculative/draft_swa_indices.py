"""Triton build_draft_swa_slots implementation for DSpark flashmla draft."""

import torch
import triton
import triton.language as tl

from ...utils.draft_swa_args import DraftSWAReplay, validate_draft_swa_inputs


@triton.jit
def _build_draft_swa_slots(
    seq_lens,
    req_pool_indices,
    valid_from,
    page_table,
    slots_out,
    lengths_out,
    batch_size,
    page_row_stride,
    num_pages,
    positions,
    final_seq_lens,
    actual_kv,
    swa_loc,
    cycle_state,
    WINDOW: tl.constexpr,
    DRAFT_WIDTH: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    SPARSE_WIDTH: tl.constexpr,
    RING_SIZE: tl.constexpr,
):
    query = tl.program_id(0)
    request = query // DRAFT_WIDTH
    live = request < batch_size
    columns = tl.arange(0, SPARSE_WIDTH)
    prefix_len = tl.load(seq_lens + request, mask=live, other=0).to(tl.int32)
    start = tl.maximum(prefix_len - WINDOW, 0)
    if positions is not None:
        # The fixed graph bucket includes padded requests. Slot lookup below
        # still uses the live prefix only, but these buffers cover the bucket.
        request_slot = tl.load(req_pool_indices + request).to(tl.int64)
        pos = tl.load(positions + query).to(tl.int64)
        tl.store(swa_loc + query, request_slot * RING_SIZE + pos % RING_SIZE)
        if query % DRAFT_WIDTH == 0:
            if final_seq_lens is None:
                # Raw graph inputs may contain arbitrary padded-row lengths.
                # prefix_len was masked by live_requests above; derive the same
                # int32 live/final values as the eager zero/cast/add chain.
                live_len = prefix_len
                final_len = live_len + DRAFT_WIDTH
            else:
                final_len = tl.load(final_seq_lens + request).to(tl.int32)
                live_len = tl.load(seq_lens + request).to(tl.int32)
            tl.store(
                actual_kv + request,
                tl.maximum(tl.where(live_len > 0, final_len, live_len), 1),
            )
            if cycle_state is not None:
                tl.store(cycle_state + request, request_slot.to(tl.int32))
    if RING_SIZE or valid_from is not None:
        pool_slot = tl.load(req_pool_indices + request, mask=live, other=0)
    if valid_from is not None:
        start = tl.maximum(
            start, tl.load(valid_from + pool_slot, mask=live, other=0).to(tl.int32)
        )
    window_len = tl.maximum(prefix_len - start, 0)
    length = tl.where(prefix_len > 0, window_len + DRAFT_WIDTH, 0)

    # Every query in the draft block sees the same prefix window and block.
    position = tl.where(
        columns < window_len, start + columns, prefix_len + columns - window_len
    )
    valid = columns < length
    if RING_SIZE:
        # Positions are nonnegative and wrap within the selected request's
        # ring; no page table is read for direct ring addressing.
        slot = pool_slot.to(tl.int32) * RING_SIZE + position % RING_SIZE
        physical = tl.where(valid & (pool_slot >= 0), slot, -1)
    else:
        valid &= position < num_pages * PAGE_SIZE
        logical_page = position // PAGE_SIZE
        page = tl.load(
            page_table + request * page_row_stride + logical_page,
            mask=valid & (logical_page < num_pages),
            other=-1,
        )
        physical = tl.where(page >= 0, page * PAGE_SIZE + position % PAGE_SIZE, -1)
    tl.store(slots_out + query * SPARSE_WIDTH + columns, physical)
    tl.store(lengths_out + query, length)


def build_draft_swa_slots(
    seq_lens: torch.Tensor,
    req_pool_indices: torch.Tensor,
    valid_from: torch.Tensor | None,
    page_table: torch.Tensor,
    slots_out: torch.Tensor,
    lengths_out: torch.Tensor,
    *,
    window: int,
    draft_width: int,
    page_size: int,
    ring_size: int = 0,
    replay: DraftSWAReplay | None = None,
) -> None:
    """Fill [queries, 1, sparse_width] slots and [queries, 1] lengths in place."""
    validate_draft_swa_inputs(
        seq_lens,
        req_pool_indices,
        valid_from,
        page_table,
        slots_out,
        lengths_out,
        window=window,
        draft_width=draft_width,
        page_size=page_size,
        ring_size=ring_size,
        replay=replay,
        require_npu=True,
    )
    sparse_width = int(slots_out.shape[-1])
    if sparse_width & (sparse_width - 1):
        raise ValueError("sparse_width must be a power of two for triton")
    if slots_out.shape[0] == 0:
        return
    _build_draft_swa_slots[(slots_out.shape[0],)](
        seq_lens,
        req_pool_indices,
        valid_from,
        None if ring_size else page_table,
        slots_out,
        lengths_out,
        seq_lens.numel() if replay is None else replay.live_requests,
        0 if ring_size else page_table.stride(0),
        page_table.shape[1],
        None if replay is None else replay.positions,
        None if replay is None else replay.final_seq_lens,
        None if replay is None else replay.actual_seq_lengths_kv,
        None if replay is None else replay.swa_loc,
        None if replay is None else replay.cycle_state,
        window,
        draft_width,
        page_size,
        sparse_width,
        ring_size,
    )


__all__ = ["build_draft_swa_slots"]
