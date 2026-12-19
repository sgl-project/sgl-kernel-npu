"""Fuse causal filtering, stable deduplication and virtual page translation."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cann import extension as tx

from ..utils.triton_utils import get_device_properties


@triton.jit
def _first_occurrences(keys, positions, WIDTH: tl.constexpr):
    """Sort by key and ordinal. Bias into normal FP32 bit patterns to preserve all 26 bits."""
    encoded = keys * WIDTH + positions + 0x3F800000
    ordered = tx.sort(encoded.to(tl.float32, bitcast=True), dim=0)
    packed = ordered.to(tl.int32, bitcast=True) - 0x3F800000
    values = packed // WIDTH
    previous = tl.gather(values, tl.maximum(0, positions - 1), axis=0)
    return values, packed % WIDTH, (positions == 0) | (values != previous)


@triton.jit(do_not_specialize=["rows", "requests", "pages", "num_key_pages"])
def _compact_pages_kernel(
    blocks,
    query_offsets,
    kv_lengths,
    block_table,
    candidate_lengths,
    logical_out,
    physical_out,
    used_out,
    launch_out,
    rows,
    requests,
    pages,
    table_stride,
    num_key_pages,
    HAS_LENGTHS: tl.constexpr,
    WIDTH: tl.constexpr,
):
    batch = tl.arange(0, 64)
    bounds = tl.load(query_offsets + batch + 1, batch < requests, other=2147483647)
    columns = tl.arange(0, WIDTH)
    for row in range(tl.program_id(0), rows, tl.num_programs(0)):
        owner = tl.sum((row >= bounds).to(tl.int32), axis=0)
        request = tl.minimum(owner, requests - 1)
        length = tl.load(kv_lengths + request)
        end = tl.load(query_offsets + request + 1)
        visible = tl.where(owner < requests, length - end + row + 1, 0)
        offset = row.to(tl.int64) * WIDTH + columns
        raw = tl.load(blocks + offset)
        valid = (raw >= 0) & (raw < pages * 8)
        if HAS_LENGTHS:
            valid = valid & (columns < tl.load(candidate_lengths + row))
        keys = tl.where(valid, raw, WIDTH * 8)
        sorted_keys, positions, first = _first_occurrences(keys, columns, WIDTH)
        block = tl.where(sorted_keys < WIDTH * 8, sorted_keys, 0)
        table = tl.load(
            block_table + request.to(tl.int64) * table_stride + columns,
            columns < pages,
            other=-1,
        )
        page = tl.gather(table, block >> 3, axis=0)
        remaining = visible - block * 8
        keep = first & (sorted_keys < WIDTH * 8) & (remaining > 0)
        keep = keep & (page >= 0) & (page < num_key_pages)
        group = tl.where(keep, tl.where(remaining >= 8, 0, WIDTH), 2 * WIDTH)
        order = tx.sort((positions + group).to(tl.float32), dim=0).to(tl.int32)
        live = order < 2 * WIDTH
        original = order % WIDTH
        logical = tl.gather(raw, original, axis=0)
        safe = tl.where(live, logical, 0)
        physical = tl.gather(table, safe >> 3, axis=0) * 8 + (safe & 7)
        tl.store(logical_out + offset, safe)
        tl.store(physical_out + offset, tl.where(live, physical, 0))
        used = tl.sum(tl.where(keep, tl.minimum(remaining, 8), 0), axis=0) * 2
        tl.store(used_out + row, used)
        tl.store(launch_out + row, tl.maximum(1, used))


def compact_indexer_pages(
    blocks, query_offsets, kv_lengths, block_table, num_key_pages, candidate_lengths
):
    if blocks.device.type != "npu":
        raise ValueError("Triton candidate compaction requires an NPU")
    rows, _, width = blocks.shape
    logical = blocks.new_empty((rows, width))
    physical = torch.empty_like(logical)
    used = blocks.new_empty(rows)
    launch = torch.empty_like(used)
    if rows:
        with torch.npu.device(blocks.device):
            _, cores = get_device_properties()
            _compact_pages_kernel[(min(rows, cores),)](
                blocks,
                query_offsets,
                kv_lengths,
                block_table,
                candidate_lengths if candidate_lengths is not None else kv_lengths,
                logical,
                physical,
                used,
                launch,
                rows,
                kv_lengths.numel(),
                block_table.shape[1],
                block_table.stride(0),
                num_key_pages,
                HAS_LENGTHS=candidate_lengths is not None,
                WIDTH=width,
            )
    return logical, physical, used, launch
