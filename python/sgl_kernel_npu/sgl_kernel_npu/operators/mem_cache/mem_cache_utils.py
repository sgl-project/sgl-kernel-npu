"""Layout requirements shared by the public KV relocation operators."""

import torch


def check_cache_move_layout(first, second, *, use_fia_nz=False):
    if first.ndim != 5 or second.ndim != 5 or first.shape[:3] != second.shape[:3]:
        raise ValueError(
            "KV caches must be 5-D and share the layer, page, and slot sizes."
        )

    for cache in (first, second):
        if cache.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("KV cache dtype must be FP16 or BF16.")
        _, pages, slots, heads, dim = cache.shape
        if heads == 0 or dim == 0:
            raise ValueError("KV cache row dimensions must be non-empty.")

        if use_fia_nz:
            if dim % 16 or not cache.is_contiguous():
                raise ValueError(
                    "NZ caches require contiguous storage and widths divisible by 16."
                )
            continue

        _, page_stride, slot_stride, head_stride, dim_stride = cache.stride()
        if (
            (pages > 1 and page_stride != slots * slot_stride)
            or (pages * slots > 1 and slot_stride < heads * dim)
            or (heads > 1 and head_stride != dim)
            or (dim > 1 and dim_stride != 1)
        ):
            raise ValueError(
                "ND caches require uniform slot strides and contiguous row payloads."
            )
