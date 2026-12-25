"""Torch reference for BF16 cache writes with a reserved padding row."""

import torch


def store_padded_cache_rows(cache, slots, rows, paired_cache=None):
    if slots.numel():
        values = torch.where((slots > 0)[:, None], rows, 0)
        indices = slots.long().clamp_min(0)
        cache.index_copy_(0, indices, values)
        if paired_cache is not None:
            paired_cache.view(cache.shape[0], -1).index_copy_(
                0, indices, values.repeat(1, 2)
            )
