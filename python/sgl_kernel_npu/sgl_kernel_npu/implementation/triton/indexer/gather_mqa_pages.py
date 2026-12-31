# SPDX-License-Identifier: Apache-2.0
"""Gather the referenced MXFP4 pages directly into token-major K and scales."""

import triton
import triton.language as tl


@triton.jit
def _gather_pages(cache, pages, keys, scales, PAGE: tl.constexpr):
    dst = tl.program_id(0)
    src = tl.load(pages + dst).to(tl.int64) * (PAGE * 68)
    key_cols = tl.arange(0, PAGE * 64)
    sf_cols = tl.arange(0, PAGE * 4)
    tl.store(keys + dst * (PAGE * 64) + key_cols, tl.load(cache + src + key_cols))
    sf = tl.load(cache + src + PAGE * 64 + sf_cols)
    tl.store(scales + dst * (PAGE * 4) + sf_cols, sf)


def gather_mqa_pages(cache, pages):
    page_size = cache.size(1) // 68
    rows = pages.numel() * page_size
    keys = cache.new_empty((rows, 64))
    scales = cache.new_empty((rows, 4))
    if rows:
        _gather_pages[(pages.numel(),)](cache, pages, keys, scales, page_size)
    return keys, scales
