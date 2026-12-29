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


def _positions(start, end, blocks, block_size):
    if blocks is None:
        return torch.arange(start, end, device="cpu")
    # A short row may have repeated padding blocks after its visible prefix.
    count = (end - start + block_size - 1) // block_size
    # Absolute block IDs omit the request's offset within its first block.
    base = blocks[:count, None] * block_size + start % block_size
    positions = (base + torch.arange(block_size, device="cpu")).flatten()
    return positions[(positions >= start) & (positions < end)]


def _score(query, weights, key):
    # Round the dot products and each head accumulation to BF16.
    dots = (key @ query.T).relu().bfloat16().float()
    scores = torch.zeros(key.size(0), device="cpu")
    for h in range(query.size(0)):
        scores = (scores + dots[:, h] * weights[h]).bfloat16().float()
    return scores
