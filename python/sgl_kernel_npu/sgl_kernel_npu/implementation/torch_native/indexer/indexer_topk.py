# SPDX-License-Identifier: Apache-2.0
"""Independent reference for ragged, index-ordered top-k."""

import torch


def indexer_topk(logits, lengths, k):
    result = torch.full((logits.size(0), k), -1, dtype=torch.int32, device="cpu")
    scores = logits.cpu().float()
    for row, length in enumerate(lengths.tolist()):
        count = min(length, k)
        ids = scores[row, :length].topk(count).indices
        result[row, :count] = ids.sort().values
    return result.to(logits.device)
