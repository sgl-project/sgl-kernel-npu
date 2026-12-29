# SPDX-License-Identifier: Apache-2.0
"""Compatibility imports for the original operator-directory examples."""
import torch

from sgl_kernel_npu.operators.mem_cache import indexer_quant_cache_packed_


def indexer_quant_cache_int8_(x, slots, cache, *, prefer_grouped=False):
    return torch.ops.npu.sgl_indexer_quant_cache_int8(
        x, slots, cache, prefer_grouped=prefer_grouped
    )


def quant_cache_fp8_(packed, x, slots, *, policy=2):
    if packed.dim() != 2 or packed.size(1) != 16896:
        raise ValueError("expected packed FP8 cache [pages, 16896]")
    return indexer_quant_cache_packed_(x, slots, packed, policy=policy)


__all__ = ["indexer_quant_cache_packed_", "indexer_quant_cache_int8_", "quant_cache_fp8_"]
