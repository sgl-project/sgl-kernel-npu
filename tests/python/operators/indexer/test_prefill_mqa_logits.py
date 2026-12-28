# SPDX-License-Identifier: Apache-2.0
"""Check token-major prefill against independent request-local page reads."""

from importlib.util import find_spec

import pytest
import torch


@pytest.mark.parametrize("page_size", [64, 128])
def test_prefill_mqa_logits(page_size):
    from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware

    if get_hardware().generation != Generation.ARCH35 or find_spec("deep_gemm") is None:
        pytest.skip("requires Ascend 950 and DeepGEMM-Ascend")

    from sgl_kernel_npu.implementation.torch_native.indexer.paged_mqa_logits import (
        paged_mqa_logits as reference,
    )
    from sgl_kernel_npu.operators.indexer import (
        gather_mqa_pages,
        prefill_mqa_logits,
        prefill_sparse_mqa_logits,
        prefill_sparse_mqa_logits_metadata,
    )

    gen = torch.Generator(device="cpu").manual_seed(137)

    def packed(*shape, low=0, high=256):
        return torch.randint(
            low, high, shape, generator=gen, device="cpu", dtype=torch.uint8
        )

    # Two requests share the first page. The second starts at a nonzero
    # gathered offset and has a partial final block. Row zero has no keys.
    pages = torch.tensor([[4, 1, 7], [4, 6, 3]], dtype=torch.int32, device="cpu")
    lengths = torch.tensor(
        [0, 1, 8, page_size + 3, 2 * page_size + 1, 3 * page_size - 3],
        dtype=torch.int32,
        device="cpu",
    )
    owners = torch.tensor([0, 0, 0, 0, 1, 1], device="cpu")
    rows = lengths.numel()
    cache = torch.cat(
        (packed(8, 64 * page_size), packed(8, 4 * page_size, low=124, high=131)), 1
    )
    q = packed(rows, 32, 64)
    scales = packed(rows, 32, 2, 2, low=124, high=131)
    weights = torch.randn(rows, 32, generator=gen, device="cpu").bfloat16()
    physical = torch.cat((pages[0, :2], pages[1])).npu()
    device_cache = cache.npu()
    kv = gather_mqa_pages(device_cache, physical)
    expected = gather_mqa_pages(device_cache, physical, impl="torch_native")
    for actual, want in zip(kv, expected):
        torch.testing.assert_close(actual, want, rtol=0, atol=0)

    inputs = q.npu(), scales.npu(), weights.npu(), kv
    starts = owners.int() * (2 * page_size)
    bounds = starts.npu(), (starts + lengths).npu()
    ref_inputs = q, scales, weights, cache, lengths, pages[owners]

    def compare(actual, expected, visible):
        actual = actual.cpu()
        for i, n in enumerate(visible.tolist()):
            torch.testing.assert_close(actual[i, :n], expected[i, :n], rtol=0, atol=0)

    dense = prefill_mqa_logits(*inputs, *bounds, 512)
    compare(dense, reference(*ref_inputs), lengths)

    # Select the last eight blocks, so compact and logical indices differ.
    size, capacity = 8, 8
    skip = ((lengths + size - 1) // size - capacity).clamp_min(0)
    blocks = skip[:, None] + torch.arange(capacity, device="cpu", dtype=torch.int32)
    absolute = blocks + (starts // size)[:, None]
    blocks.masked_fill_(blocks * size >= lengths[:, None], torch.iinfo(torch.int32).max)
    schedule = prefill_sparse_mqa_logits_metadata(
        *bounds, kv[0].size(0), absolute.npu(), size
    )
    sparse = prefill_sparse_mqa_logits(*inputs, schedule)
    compare(sparse, reference(*ref_inputs, blocks, size), lengths - skip * size)
