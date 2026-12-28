"""Eager INT8 reference over logical candidate blocks in a paged key cache."""

import torch


def quant_sparse_lightning_indexer(
    q,
    k,
    weights,
    q_scale,
    k_scale,
    topk,
    quant_mode,
    *,
    candidate_block_indices,
    candidate_block_length,
    candidate_block_size,
    cu_seqlens_q,
    seqused_k,
    block_table,
    layout_q,
    layout_k,
    mask_mode=0,
    cmp_ratio=1,
    cmp_residual_k=None,
    metadata=None,
    max_seqlen_q=-1,
    cu_seqlens_k=None,
    seqused_q=None,
    output_idx_offset=None,
    return_value=0,
):
    if (layout_q, layout_k, quant_mode) != ("TND", "PA_BBND", 2):
        raise NotImplementedError(
            "The INT8 reference requires TND queries and PA_BBND keys"
        )
    if candidate_block_size != 8 or mask_mode not in (0, 3) or return_value:
        raise NotImplementedError(
            "Expected 8-key blocks, mask_mode 0 or 3 and return_value=0"
        )
    if any(x is not None for x in (cu_seqlens_k, seqused_q, output_idx_offset)):
        raise NotImplementedError(
            "The reference uses cu_seqlens_q and seqused_k without offsets"
        )

    # The schedule is opaque. Derive the visible keys from the inputs alone.
    device = q.device
    q, k, weights, q_scale, k_scale = (
        x.cpu().float() for x in (q, k, weights, q_scale, k_scale)
    )
    table = block_table.cpu().long()
    blocks = candidate_block_indices.cpu().long()
    counts = candidate_block_length.reshape(-1).tolist()
    cu = cu_seqlens_q.tolist()
    offsets = torch.arange(candidate_block_size, device="cpu")
    indices = torch.full((q.shape[0], 1, topk), -1, dtype=torch.int32, device="cpu")
    for batch, length in enumerate(seqused_k.tolist()):
        end = cu[batch + 1]
        residual = 0 if cmp_residual_k is None else int(cmp_residual_k[batch])
        for row in range(cu[batch], end):
            visible = length
            if mask_mode == 3:
                visible = (length * cmp_ratio + residual - (end - row - 1)) // cmp_ratio
            ids = blocks[row, 0, : counts[row]]
            positions = (ids[:, None] * candidate_block_size + offsets).flatten()
            positions = positions[(positions >= 0) & (positions < visible)]
            if positions.numel() == 0:
                continue
            page = table[batch, positions // k.shape[1]]
            slot = positions % k.shape[1]
            keys = k[page, slot, 0] * k_scale[page, slot, 0, None]
            query = q[row] * q_scale[row, :, None]
            scores = ((query @ keys.T).relu() * weights[row, :, None]).sum(0)
            count = min(topk, positions.numel())
            indices[row, 0, :count] = positions[scores.topk(count).indices].int()
    return indices.to(device), torch.empty(0, dtype=torch.bfloat16, device=device)
