"""Torch reference for a single cache with a reserved padding row."""

import torch


def store_padded_cache_rows(cache, slots, rows):
    if slots.numel():
        values = torch.where((slots > 0)[:, None], rows, 0)
        cache.index_copy_(0, slots.long().clamp_min(0), values)
