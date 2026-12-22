"""Public fused QSA logical-to-physical slot resolution with Ascend 950 CCE backend."""

from __future__ import annotations

from typing import Optional

import torch

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator


def _cce_l2p_available() -> bool:
    return hasattr(torch.ops, "cce") and hasattr(
        torch.ops.cce, "qsa_logical_to_physical"
    )


@register_impl(
    "indexer.qsa_logical_to_physical",
    "cce",
    supported_generations={Generation.ARCH35},
)
@register_impl(
    "indexer.qsa_logical_to_physical",
    "auto",
    supported_generations={Generation.ARCH35},
)
def _l2p_cce(
    logical_indices,
    token_to_batch_idx,
    sequence_lengths,
    table,
    row_req_pool_indices=None,
    query_positions=None,
    dense_prefix_limit=0,
    block_compress_ratio=1,
):
    if (
        _cce_l2p_available()
        and logical_indices.device.type == "npu"
        and logical_indices.ndim == 2
        and table.ndim == 2
        and table.dtype in (torch.int32, torch.int64)
        and logical_indices.dtype in (torch.int32, torch.int64)
        and (block_compress_ratio == 1 or logical_indices.shape[1] <= 2048)
    ):
        return torch.ops.cce.qsa_logical_to_physical(
            logical_indices,
            token_to_batch_idx,
            sequence_lengths,
            table,
            row_req_pool_indices,
            query_positions,
            int(dense_prefix_limit),
            int(block_compress_ratio),
        )
    return _l2p_torch(
        logical_indices,
        token_to_batch_idx,
        sequence_lengths,
        table,
        row_req_pool_indices=row_req_pool_indices,
        query_positions=query_positions,
        dense_prefix_limit=dense_prefix_limit,
        block_compress_ratio=block_compress_ratio,
    )


@register_impl(
    "indexer.qsa_logical_to_physical",
    "auto",
    supported_generations={Generation.ARCH22},
)
@register_impl(
    "indexer.qsa_logical_to_physical",
    "torch_native",
    supported_generations={Generation.ARCH22, Generation.ARCH35},
)
def _l2p_torch(
    logical_indices,
    token_to_batch_idx,
    sequence_lengths,
    table,
    row_req_pool_indices=None,
    query_positions=None,
    dense_prefix_limit=0,
    block_compress_ratio=1,
):
    seq_ids = token_to_batch_idx.long()
    row_lengths = sequence_lengths.to(torch.int32).index_select(0, seq_ids)
    if block_compress_ratio > 1:
        from .qsa_expansion import expand_qsa_blocks

        qpos = query_positions if query_positions is not None else (row_lengths - 1)
        logical = expand_qsa_blocks(
            logical_indices,
            qpos,
            row_lengths,
            block_compress_ratio,
            logical_indices.shape[1] * block_compress_ratio,
        )
    else:
        logical = logical_indices
    valid = (logical >= 0) & (logical < row_lengths.unsqueeze(1))
    row_ids = (
        row_req_pool_indices.long().index_select(0, seq_ids)
        if row_req_pool_indices is not None
        else seq_ids
    )
    safe = logical.clamp(min=0, max=table.shape[1] - 1).long()
    slots = table[row_ids[:, None], safe]
    return torch.where(valid, slots, torch.full_like(slots, -1)).to(torch.int32)


@register_operator("indexer.qsa_logical_to_physical")
def qsa_logical_to_physical(
    logical_indices: torch.Tensor,
    token_to_batch_idx: torch.Tensor,
    sequence_lengths: torch.Tensor,
    table: torch.Tensor,
    *,
    row_req_pool_indices: Optional[torch.Tensor] = None,
    query_positions: Optional[torch.Tensor] = None,
    dense_prefix_limit: int = 0,
    block_compress_ratio: int = 1,
    impl: str = "auto",
) -> torch.Tensor:
    """Resolve QSA logical token (or compressed block) indices to physical KV slots."""
    return get_impl_by_name("indexer.qsa_logical_to_physical", impl)(
        logical_indices,
        token_to_batch_idx,
        sequence_lengths,
        table,
        row_req_pool_indices=row_req_pool_indices,
        query_positions=query_positions,
        dense_prefix_limit=dense_prefix_limit,
        block_compress_ratio=block_compress_ratio,
    )
