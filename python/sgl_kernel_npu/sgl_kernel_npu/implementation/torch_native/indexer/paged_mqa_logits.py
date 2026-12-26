# SPDX-License-Identifier: Apache-2.0
"""Independent CPU reference for dense and sparse MXFP4 index scoring."""

import torch


def _unpack(data, scales):
    # E2M1 stores the first element in the low nibble. One E8M0 exponent
    # applies to each group of 32 unpacked values.
    lut = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device="cpu")
    nibbles = torch.stack((data & 15, data >> 4), dim=-1).flatten(-2)
    values = lut[(nibbles & 7).long()] * (1 - 2 * (nibbles >> 3).float())
    return values * torch.exp2(scales.float() - 127).repeat_interleave(32, dim=-1)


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
        if blocks is None:
            positions = torch.arange(length, device="cpu")
        else:
            base = blocks[row, :, None] * block_size
            positions = (base + torch.arange(block_size, device="cpu")).flatten()
            positions = positions[positions < length]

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
        # Round the dot products and each head accumulation to BF16.
        dots = (key @ query[row].T).relu().bfloat16().float()
        scores = torch.zeros(len(positions), device="cpu")
        for h in range(heads):
            scores = (scores + dots[:, h] * weights[row, h]).bfloat16().float()
        result[row, : len(positions)] = scores
    return result.to(q.device)
