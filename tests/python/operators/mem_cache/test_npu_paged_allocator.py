"""Regress NPU page mapping and reuse one kernel per page size and length dtype."""

import itertools

import pytest
import torch


@pytest.mark.parametrize("page_size", [96, 128], ids=["page-96", "page-128"])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64], ids=["int32", "int64"])
def test_mapping_and_specialization(page_size, dtype):
    from sgl_kernel_npu.implementation.triton.mem_cache.alloc_extend_indices_small_page import (
        alloc_extend_kernel,
    )

    large_prefix = 2**24 + (2**40 if dtype == torch.int64 else 0)
    # Keep the 28 launches together to compare all compiler hashes, including under xdist.
    scenarios = [
        ("zero-growth", 1, 0, 256),
        ("empty-prefix-multiple-tiles", 1, 4097, 0),
        ("partial-prefix-multiple-tiles", 1, 8193, 256),
        ("single-token", 4, 1, 256),
        ("page-crossing", 5, 129, 256),
        ("batch-over-256", 257, 4, 256),
        ("large-absolute-length", 4, 128, large_prefix),
    ]
    hashes = {}
    for (name, batch, extension, base), (free_offset, last_offset) in itertools.product(
        scenarios, itertools.product((0, 1), repeat=2)
    ):
        case = (name, free_offset, last_offset)
        prefix = [
            base + (0, 1, page_size // 2, page_size - 1)[i % 4] for i in range(batch)
        ]
        growth = [extension if i % 3 != 1 else 0 for i in range(batch)]
        last = [
            page_size * (8000 + 8 * i) + (p - 1) % page_size if p else -1
            for i, p in enumerate(prefix)
        ]
        needed = sum(
            (p + g + page_size - 1) // page_size - (p + page_size - 1) // page_size
            for p, g in zip(prefix, growth)
        )
        pages = [20000 + 3 * i for i in range(needed)]
        expected, cursor = [], 0
        for p, g, loc in zip(prefix, growth, last):
            old = min(g, (-p) % page_size)
            expected.extend(loc + j + 1 for j in range(old))
            remaining = g - old
            expected.extend(
                pages[cursor + j // page_size] * page_size + j % page_size
                for j in range(remaining)
            )
            cursor += (remaining + page_size - 1) // page_size
        assert cursor == needed, case

        pre = torch.tensor(prefix, dtype=dtype, device="npu")
        seq = torch.tensor(
            [p + g for p, g in zip(prefix, growth)], dtype=dtype, device="npu"
        )
        last_base = torch.tensor(
            [0] * last_offset + last, dtype=torch.int64, device="npu"
        )
        free_base = torch.tensor(
            [0] * free_offset + pages + [0], dtype=torch.int64, device="npu"
        )
        out_base = torch.full(
            (len(expected) + 64,), -99, dtype=torch.int64, device="npu"
        )

        compiled = alloc_extend_kernel[(batch,)](
            pre,
            seq,
            last_base[last_offset:],
            free_base[free_offset : free_offset + needed],
            out_base[32:-32],
            page_size,
        )
        assert out_base.cpu().tolist() == [-99] * 32 + expected + [-99] * 32, case
        hashes.setdefault(compiled.hash, []).append(case)

    assert len(hashes) == 1, hashes
