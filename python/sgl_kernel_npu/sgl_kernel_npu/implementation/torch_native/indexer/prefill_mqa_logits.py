# SPDX-License-Identifier: Apache-2.0
"""CPU references for token-major MXFP4 scoring."""

import torch

from ._mqa import _positions, _score, _unpack


def prefill_mqa_logits(
    q, scales, weights, kv, starts, ends, width, blocks=None, block_size=None
):
    rows, heads, _ = q.shape
    result = torch.full((rows, width), -torch.inf, dtype=torch.bfloat16, device="cpu")
    query = _unpack(q.cpu(), scales.cpu().view(rows, heads, 4))
    weights = weights.cpu().float()
    keys = _unpack(kv[0].cpu(), kv[1].cpu())
    if blocks is not None:
        blocks = blocks.cpu().long()
    for row, (start, end) in enumerate(zip(starts.tolist(), ends.tolist())):
        positions = _positions(
            start, end, None if blocks is None else blocks[row], block_size
        )
        result[row, : len(positions)] = _score(
            query[row], weights[row], keys[positions]
        )
    return result.to(q.device)


def prefill_sparse_mqa_logits_metadata(starts, ends, num_keys, blocks, block_size):
    return starts, ends, blocks, block_size


def prefill_sparse_mqa_logits(q, scales, weights, kv, metadata):
    starts, ends, blocks, block_size = metadata
    return prefill_mqa_logits(
        q,
        scales,
        weights,
        kv,
        starts,
        ends,
        blocks.size(1) * block_size,
        blocks,
        block_size,
    )
