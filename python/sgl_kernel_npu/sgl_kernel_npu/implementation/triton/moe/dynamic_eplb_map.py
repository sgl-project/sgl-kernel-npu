"""Fused dynamic replica selection, padding and optional route counting."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["rows"])
def _dynamic_eplb_map_kernel(
    ids,
    weights,
    mapping,
    replica_counts,
    replica_offsets,
    samples,
    num_live,
    counts,
    out_ids,
    out_weights,
    rows,
    map_stride,
    experts,
    copies,
    physical,
    TOP_K: tl.constexpr,
    RANK_INVARIANT: tl.constexpr,
    PADDED: tl.constexpr,
    RECORD: tl.constexpr,
    BLOCK: tl.constexpr,
    REPLICA_TILE: tl.constexpr,
    COUNT_TILE: tl.constexpr,
    COMPACT: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < rows * TOP_K
    logical = tl.load(ids + offsets, mask, other=0)
    values = tl.load(weights + offsets, mask, other=0.0)
    logical = tl.where(logical == -1, experts - 1, logical)
    valid = (logical >= 0) & (logical < experts)
    safe_logical = tl.where(valid, logical, 0)
    if REPLICA_TILE:
        expert = tl.arange(0, REPLICA_TILE)
        local_counts = tl.load(replica_counts + expert, expert < experts, other=1)
        replicas = tl.gather(local_counts.to(tl.int32), safe_logical, axis=0)
    else:
        replicas = tl.load(replica_counts + safe_logical).to(tl.int32)
    if RANK_INVARIANT:
        selection = offsets // TOP_K
    else:
        selection = tl.load(samples + offsets, mask, other=0)
    slot = selection % tl.maximum(replicas, 1)
    if COMPACT:
        starts = tl.load(replica_offsets + expert, expert < experts, other=0)
        address = tl.gather(starts, safe_logical, axis=0) + slot
        valid = valid & (address >= 0) & (address < copies)
        table = tl.load(mapping + expert, expert < copies, other=0).to(tl.int32)
        mapped = tl.gather(table, tl.where(valid, address, 0), axis=0)
    else:
        valid = valid & (slot >= 0) & (slot < copies)
        address = safe_logical * map_stride + tl.where(valid, slot, 0)
        mapped = tl.load(mapping + address).to(tl.int32)
    mapped = tl.where(valid, mapped, -1)
    live = mask
    if PADDED:
        live = live & (offsets < tl.load(num_live).to(tl.int32) * TOP_K)
        values = tl.where(live, values, 0.0)
    tl.store(out_ids + offsets, mapped, mask)
    tl.store(out_weights + offsets, values, mask)
    if RECORD:
        if COUNT_TILE:
            column = tl.arange(0, COUNT_TILE)
            hits = (mapped[:, None] == column[None, :]) & live[:, None]
            total = tl.sum(hits.to(tl.int32), axis=0)
            tl.atomic_add(counts + column, total, mask=column < physical)
        else:
            record = live & (mapped >= 0) & (mapped < physical)
            tl.atomic_add(counts + mapped, 1, mask=record)


def dynamic_eplb_map(
    topk_ids,
    topk_weights,
    logical_to_physical,
    replica_counts,
    *,
    rank_invariant=False,
    samples=None,
    num_token_non_padded=None,
    count_buf=None,
    replica_offsets=None,
):
    if topk_ids.device.type != "npu":
        raise ValueError("Triton dynamic EPLB requires an NPU")
    rows, topk = topk_ids.shape
    if topk_ids.numel() > 2**31 - 1:
        raise ValueError("routing outputs exceed int32 addressing")
    compact = replica_offsets is not None
    if not compact:
        experts, copies = logical_to_physical.shape
        if (experts - 1) * logical_to_physical.stride(0) + copies > 2**31 - 1:
            raise ValueError("routing matrix exceeds int32 addressing")
    topk_ids = topk_ids.contiguous()
    topk_weights = topk_weights.contiguous()
    out_ids = torch.empty_like(topk_ids)
    out_weights = torch.empty_like(topk_weights)
    if not rows:
        return out_ids, out_weights

    record = count_buf is not None
    physical = count_buf.numel() if record else 0
    block = 32 if compact else (8 if topk_ids.numel() <= 8 else 16)
    table_tile = 512
    with torch.npu.device(topk_ids.device):
        _dynamic_eplb_map_kernel[(triton.cdiv(topk_ids.numel(), block),)](
            topk_ids,
            topk_weights,
            logical_to_physical,
            replica_counts,
            replica_offsets,
            samples if samples is not None else topk_ids,
            num_token_non_padded if num_token_non_padded is not None else topk_ids,
            count_buf if record else out_ids,
            out_ids,
            out_weights,
            rows,
            logical_to_physical.stride(0),
            replica_counts.numel(),
            logical_to_physical.shape[-1],
            physical,
            TOP_K=topk,
            RANK_INVARIANT=rank_invariant,
            PADDED=num_token_non_padded is not None,
            RECORD=record,
            BLOCK=block,
            REPLICA_TILE=table_tile if replica_counts.numel() <= table_tile else 0,
            COUNT_TILE=table_tile if 0 < physical <= table_tile else 0,
            COMPACT=compact,
        )
    return out_ids, out_weights
