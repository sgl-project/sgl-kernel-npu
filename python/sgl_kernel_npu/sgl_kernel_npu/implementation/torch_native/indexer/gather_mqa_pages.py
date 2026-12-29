# SPDX-License-Identifier: Apache-2.0


def gather_mqa_pages(cache, pages):
    size = cache.size(1) // 68
    selected = cache.index_select(0, pages)
    keys, scales = selected.split((size * 64, size * 4), dim=1)
    return keys.contiguous().view(-1, 64), scales.contiguous().view(-1, 4)
