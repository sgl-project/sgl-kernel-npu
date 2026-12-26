"""Normalize MegaMoE routing and prepare optional activation padding."""

import torch
import triton
import triton.language as tl

from ..utils.triton_utils import get_device_properties


@triton.jit(do_not_specialize=["tokens", "output_rows"])
def _prepare_mega_moe_inputs_kernel(
    hidden_states,
    topk_ids,
    topk_weights,
    activations,
    indices,
    weights,
    mask,
    tokens,
    output_rows,
    hidden_stride,
    id_stride,
    weight_stride,
    HIDDEN: tl.constexpr,
    TOP_K: tl.constexpr,
    WEIGHT_SCALE: tl.constexpr,
    LOCAL_ROWS: tl.constexpr,
    COPY_HIDDEN: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_HIDDEN: tl.constexpr,
):
    for start in range(
        tl.program_id(0) * BLOCK_ROWS, output_rows, tl.num_programs(0) * BLOCK_ROWS
    ):
        row = start + tl.arange(0, BLOCK_ROWS)
        rank = tl.arange(0, BLOCK_K)
        source_mask = (row[:, None] < tokens) & (rank[None, :] < TOP_K)
        id_offsets = row[:, None].to(tl.int64) * id_stride + rank[None, :]
        weight_offsets = row[:, None].to(tl.int64) * weight_stride + rank[None, :]
        expert = tl.load(topk_ids + id_offsets, mask=source_mask, other=0).to(tl.int32)
        weight = tl.load(topk_weights + weight_offsets, mask=source_mask, other=0.0).to(
            tl.float32
        )
        negative = tl.sum((expert < 0).to(tl.int32), axis=1)
        nonzero = tl.sum((weight != 0).to(tl.int32), axis=1)
        active = (negative == 0) & (nonzero != 0)
        if WEIGHT_SCALE != 1.0:
            weight = weight * WEIGHT_SCALE
        dest = row[:, None] * TOP_K + rank[None, :]
        dest_mask = (row[:, None] < output_rows) & (rank[None, :] < TOP_K)
        tl.store(
            indices + dest,
            tl.where(active[:, None], expert, rank[None, :]),
            mask=dest_mask,
        )
        tl.store(weights + dest, tl.where(active[:, None], weight, 0.0), mask=dest_mask)
        if not LOCAL_ROWS:
            tl.store(mask + row, active.to(tl.int8), mask=row < output_rows)
        if COPY_HIDDEN:
            live = active if LOCAL_ROWS else row < tokens
            for offset in range(0, HIDDEN, BLOCK_HIDDEN):
                column = offset + tl.arange(0, BLOCK_HIDDEN)
                input_offsets = (
                    row[:, None].to(tl.int64) * hidden_stride + column[None, :]
                )
                values = tl.load(
                    hidden_states + input_offsets,
                    mask=live[:, None] & (column[None, :] < HIDDEN),
                    other=0.0,
                )
                tl.store(
                    activations + row[:, None] * HIDDEN + column[None, :],
                    values,
                    mask=(row[:, None] < output_rows) & (column[None, :] < HIDDEN),
                )


def prepare_mega_moe_inputs(
    hidden_states, topk_ids, topk_weights, capacity, weight_scale
):
    if hidden_states.device.type != "npu":
        raise ValueError("Triton MegaMoE preparation requires an NPU")
    tokens, top_k = topk_ids.shape
    hidden = hidden_states.shape[1]
    local = capacity is None
    output_rows = max(1, tokens) if local else capacity
    device = hidden_states.device
    copy_hidden = local or output_rows != tokens or not hidden_states.is_contiguous()
    activations = (
        hidden_states.new_empty((output_rows, hidden)) if copy_hidden else hidden_states
    )
    indices = torch.empty((output_rows, top_k), dtype=torch.int32, device=device)
    weights = torch.empty_like(indices, dtype=torch.float32)
    mask = None if local else torch.empty(output_rows, dtype=torch.int8, device=device)
    if not tokens:
        activations.zero_()
        indices.copy_(
            torch.arange(top_k, dtype=torch.int32, device=device).expand_as(indices)
        )
        weights.zero_()
        if mask is not None:
            mask.zero_()
        return activations, indices, weights, mask
    block_rows = 4 if copy_hidden else 16
    with torch.npu.device(device):
        _, cores = get_device_properties()
        programs = min(cores, triton.cdiv(output_rows, block_rows))
        _prepare_mega_moe_inputs_kernel[(programs,)](
            hidden_states,
            topk_ids,
            topk_weights,
            activations,
            indices,
            weights,
            mask if mask is not None else indices,
            tokens,
            output_rows,
            hidden_states.stride(0),
            topk_ids.stride(0),
            topk_weights.stride(0),
            HIDDEN=hidden,
            TOP_K=top_k,
            WEIGHT_SCALE=weight_scale,
            LOCAL_ROWS=local,
            COPY_HIDDEN=copy_hidden,
            BLOCK_ROWS=block_rows,
            BLOCK_K=max(8, triton.next_power_of_2(top_k)),
            BLOCK_HIDDEN=min(1024, triton.next_power_of_2(hidden)),
        )
    return activations, indices, weights, mask
