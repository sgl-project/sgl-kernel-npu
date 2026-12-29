# SPDX-License-Identifier: Apache-2.0
"""Independent CPU reference for dense and sparse MXFP4 index scoring."""

import torch

from ._mqa import _positions, _score, _unpack


def paged_mqa_logits_metadata(lengths, pages, owners, num_heads):
    return lengths, pages


def paged_sparse_mqa_logits_metadata(
    lengths, pages, owners, page_size, blocks, block_size
):
    return lengths, pages, blocks, block_size


def paged_mqa_logits(
    q, scales, weights, cache, lengths, pages, blocks=None, block_size=None
):
    rows, heads, _ = q.shape
    page_size = cache.size(1) // 68
    width = pages.size(1) * page_size if blocks is None else blocks.size(1) * block_size
    result = torch.full((rows, width), -torch.inf, dtype=torch.bfloat16, device="cpu")
    query = _unpack(q.cpu(), scales.cpu().view(rows, heads, 4))
    weights = weights.cpu().float()
    pages = pages.cpu().long()
    if blocks is not None:
        blocks = blocks.cpu().long()
    for row, length in enumerate(lengths.view(-1).tolist()):
        if not length:
            continue
        positions = _positions(
            0, length, None if blocks is None else blocks[row], block_size
        )

        # Transfer just the referenced pages, never the whole serving pool.
        physical = pages[row, positions // page_size]
        unique, inverse = physical.unique(return_inverse=True)
        selected = cache.index_select(0, unique.to(cache.device)).cpu()
        keys, sf = selected.split((page_size * 64, page_size * 4), dim=1)
        slots = positions % page_size
        key = _unpack(
            keys.reshape(-1, page_size, 64)[inverse, slots],
            sf.reshape(-1, page_size, 4)[inverse, slots],
        )
        result[row, : len(positions)] = _score(query[row], weights[row], key)
    return result.to(q.device)
