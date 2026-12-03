"""Tensor-only Triton row metadata for sparse KV and split MemFabric copies."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .copy_rows_metadata import _copy_rows_metadata_kernel as _copy_rows_metadata_kernel
from .copy_rows_metadata import copy_rows_metadata as copy_rows_metadata
from .prefill_plan import _prefill_plan_kernel as _prefill_plan_kernel
from .prefill_plan import prefill_plan as prefill_plan


@triton.jit
def _mtp_rows_kernel(
    requests,
    seq_lens,
    positions,
    locations,
    counts,
    slots_out,
    positions_out,
    valid_out,
    destination_out,
    N: tl.constexpr,
    OUT_N: tl.constexpr,
    Q: tl.constexpr,
    REQUEST_ROWS: tl.constexpr,
    CONTEXT: tl.constexpr,
    HAS_LOC: tl.constexpr,
    DRAFT: tl.constexpr,
    REQ_STRIDE: tl.constexpr,
    SEQ_STRIDE: tl.constexpr,
    POS_STRIDE: tl.constexpr,
    LOC_STRIDE: tl.constexpr,
    COUNT_STRIDE: tl.constexpr,
    PUBLISH: tl.constexpr,
    HOST_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = i // Q
    req = tl.load(requests + row * REQ_STRIDE, i < N, other=0).to(tl.int64)
    length = tl.load(seq_lens + row * SEQ_STRIDE, i < N, other=0)
    pos = tl.load(positions + i * POS_STRIDE, i < N, other=-1).to(tl.int64)
    live = (req > 0) & (req < REQUEST_ROWS) & (length > 0)
    live = live & (pos >= 0) & (pos < CONTEXT)
    if DRAFT:
        count = tl.load(counts + row * COUNT_STRIDE, i < N, other=0)
        live = live & (i % Q < count)
    if HAS_LOC:
        loc = tl.load(locations + i * LOC_STRIDE, i < OUT_N, other=-1).to(tl.int64)
        live = live & (loc >= 0)
    if PUBLISH:
        live = live & (loc < HOST_CAPACITY) & (i < N)
        tl.store(slots_out + i, i, i < OUT_N)
        tl.store(destination_out + i, loc, i < OUT_N)
    else:
        tl.store(slots_out + i, req, i < OUT_N)
    tl.store(positions_out + i, pos, i < OUT_N)
    tl.store(valid_out + i, live, i < OUT_N)


def mtp_rows(
    requests,
    seq_lens,
    input_positions,
    locations,
    counts,
    query_width,
    request_rows,
    context_len,
    *,
    publication_rows=None,
    host_capacity=0,
):
    """Materialize request IDs, positions and masks in a single device launch."""
    if not isinstance(query_width, int) or query_width <= 0 or requests.ndim != 1:
        raise ValueError("MTP requires a positive query width and 1-D request IDs")
    if seq_lens.shape != requests.shape or requests.numel() == 0:
        raise ValueError("MTP request IDs and sequence lengths must match")
    logical_tokens = requests.numel() * query_width
    if input_positions.numel() < logical_tokens:
        raise ValueError("MTP positions cannot truncate the logical query window")
    if locations is not None and locations.numel() < logical_tokens:
        raise ValueError("MTP locations cannot truncate the logical query window")
    if counts is not None and counts.shape != requests.shape:
        raise ValueError("MTP acceptance counts must match the request batch")
    if publication_rows is not None and (
        publication_rows < logical_tokens
        or locations is None
        or locations.numel() != publication_rows
        or host_capacity <= 0
    ):
        raise ValueError("MTP publication requires complete physical rows and capacity")
    shape = (
        (requests.numel(), query_width)
        if publication_rows is None
        else (publication_rows,)
    )
    slots = torch.empty(shape, dtype=torch.long, device=input_positions.device)
    positions = torch.empty_like(slots)
    valid = torch.empty(shape, dtype=torch.bool, device=slots.device)
    destination = torch.empty_like(slots) if publication_rows is not None else None
    draft = counts is not None
    input_positions = input_positions.reshape(-1)
    locations = locations.reshape(-1) if locations is not None else None
    _mtp_rows_kernel[(triton.cdiv(slots.numel(), 32),)](
        requests,
        seq_lens,
        input_positions,
        locations,
        counts,
        slots,
        positions,
        valid,
        destination,
        logical_tokens,
        slots.numel(),
        query_width,
        request_rows,
        context_len,
        locations is not None,
        draft,
        requests.stride(0),
        seq_lens.stride(0),
        input_positions.stride(0),
        locations.stride(0) if locations is not None else 0,
        counts.stride(0) if counts is not None else 0,
        publication_rows is not None,
        host_capacity,
        32,
    )
    if publication_rows is not None:
        return slots, destination, positions, valid
    return slots, positions, valid
