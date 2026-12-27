"""One pass over fixed-width verify requests, without a prefix sum."""

import torch
import triton
import triton.language as tl

from ..utils.triton_utils import get_device_properties


@triton.jit(do_not_specialize=["batch", "requests", "context"])
def _uniform_window_kernel(
    indices,
    table,
    prefixes,
    bonus,
    positions,
    anchors,
    slots,
    batch,
    requests,
    context,
    index_stride,
    table_stride,
    table_step,
    prefix_stride,
    bonus_stride,
    position_stride,
    position_step,
    anchor_stride,
    WIDTH: tl.constexpr,
):
    columns = tl.arange(0, 64)
    mask = columns < WIDTH
    for row in range(tl.program_id(0), batch, tl.num_programs(0)):
        base = row.to(tl.int64)
        request = tl.load(indices + base * index_stride).to(tl.int64)
        start = tl.load(prefixes + base * prefix_stride).to(tl.int64)
        token = tl.load(bonus + base * bonus_stride)
        offsets = start + columns
        valid = (
            (request >= 0) & (request < requests) & (offsets >= 0) & (offsets < context)
        )
        address = tl.where(valid, request * table_stride + offsets * table_step, 0)
        values = tl.load(table + address, mask & valid, other=0)
        tl.store(slots + base * WIDTH + columns, values, mask)
        tl.store(
            positions + base * position_stride + columns * position_step, offsets, mask
        )
        tl.store(anchors + base * anchor_stride, token)


def build_uniform_verify_window(indices, table, prefixes, bonus, positions, anchors):
    if table.device.type != "npu":
        raise ValueError("Triton verify windows require an NPU")
    batch, width = positions.shape
    slots = table.new_empty(batch * width)
    if batch:
        with torch.npu.device(table.device):
            _, cores = get_device_properties()
            _uniform_window_kernel[(min(batch, cores),)](
                indices,
                table,
                prefixes,
                bonus,
                positions,
                anchors,
                slots,
                batch,
                table.shape[0],
                table.shape[1],
                indices.stride(0),
                table.stride(0),
                table.stride(1),
                prefixes.stride(0),
                bonus.stride(0),
                positions.stride(0),
                positions.stride(1),
                anchors.stride(0),
                WIDTH=width,
            )
    return slots
