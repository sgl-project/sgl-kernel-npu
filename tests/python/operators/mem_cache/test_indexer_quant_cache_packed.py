# SPDX-License-Identifier: Apache-2.0
"""A3 packed Indexer cache tests against an independent INT8 quantize + scatter."""

import pytest

torch = pytest.importorskip("torch")
torch_npu = pytest.importorskip("torch_npu")

import sgl_kernel_npu  # noqa: F401
from sgl_kernel_npu.operators.mem_cache import indexer_quant_cache_packed_


@pytest.fixture
def a3():
    if not torch.npu.is_available() or not torch.npu.get_device_name().startswith("Ascend910_93"):
        pytest.skip("requires an A3 NPU")
    if not hasattr(torch.ops.npu, "sgl_indexer_quant_cache_packed"):
        pytest.skip("wheel did not select indexer_quant_cache_packed")
    return torch.device("npu", torch.npu.current_device())


@pytest.mark.parametrize("prefer_grouped", [False, True])
@pytest.mark.parametrize("n", [0, 1, 31, 32, 33, 128, 129, 639, 640, 641, 5121])
def test_packed_cache(a3, n, prefer_grouped):
    gen = torch.Generator().manual_seed(420 + n)
    pages = (n + 127) // 128 + 2
    x = torch.randn(n, 128, generator=gen, dtype=torch.bfloat16).to(a3)
    initial = torch.randint(0, 256, (pages, 16640), dtype=torch.uint8, generator=gen)
    slots = torch.arange(n, dtype=torch.int32) + 3
    if n >= 128:
        slots[32:64] = slots[32:64].flip(0)
        slots[65], slots[80] = -1, pages * 128
    expected = initial.clone()
    if n:
        k, scales = torch_npu.npu_dynamic_quant(x, dst_type=torch.int8)
        valid = (slots >= 0) & (slots < pages * 128)
        pos = slots[valid].long()
        page, row = pos // 128, pos % 128
        keys = expected[:, :16384].view(pages, 128, 128)
        keys[page, row] = k.cpu().view(torch.uint8)[valid]
        expected[:, 16384:].view(torch.float16)[page, row] = scales.half().cpu().flatten()[valid]

    for implementation in ("auto", "ascendc"):
        cache = initial.to(a3)
        original_ptr = cache.data_ptr()
        result = indexer_quant_cache_packed_(
            x, slots.to(a3), cache, prefer_grouped=prefer_grouped, impl=implementation
        )
        assert result is None and cache.data_ptr() == original_ptr
        assert torch.equal(cache.cpu(), expected)


def test_packed_cache_compatibility(a3):
    x = torch.randn(128, 128, dtype=torch.bfloat16).to(a3)
    slots = torch.arange(128, dtype=torch.int32).to(a3)
    cache = torch.zeros(2, 16640, dtype=torch.uint8, device=a3)
    expected = cache.clone()
    indexer_quant_cache_packed_(x, slots, cache)
    torch.ops.npu.sgl_indexer_quant_cache_int8(x, slots, expected, prefer_grouped=False)
    assert torch.equal(cache.cpu(), expected.cpu())
    with pytest.raises(RuntimeError, match="policy"):
        indexer_quant_cache_packed_(x, slots, cache, policy=0)
    with pytest.raises(RuntimeError, match="page width"):
        indexer_quant_cache_packed_(x, slots, torch.empty(2, 16896, dtype=torch.uint8, device=a3))
    with pytest.raises(RuntimeError, match="INT32"):
        indexer_quant_cache_packed_(x, slots.long(), cache)
    with pytest.raises(RuntimeError, match="contiguous"):
        indexer_quant_cache_packed_(x.t(), slots, cache)
