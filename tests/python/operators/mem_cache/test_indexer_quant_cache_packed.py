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


@pytest.mark.parametrize(
    "n, prefer_grouped",
    [(0, False), (1, False), (128, False), (128, True), (129, True), (5121, False)],
)
def test_packed_cache(a3, n, prefer_grouped):
    gen = torch.Generator(device="cpu").manual_seed(420 + n)
    pages = (n + 127) // 128 + 2
    x = torch.randn(n, 128, generator=gen, dtype=torch.bfloat16, device="cpu").to(a3)
    initial = torch.randint(
        0, 256, (pages, 16640), dtype=torch.uint8, generator=gen, device="cpu"
    )
    slots = torch.arange(n, dtype=torch.int32, device="cpu")
    if n == 128 and not prefer_grouped:
        slots = torch.randperm(
            pages * 128, generator=gen, dtype=torch.int32, device="cpu"
        )[:n]
    elif n > 128:
        slots += 3  # Force a group across a page boundary.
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

    cache = initial.to(a3)
    ids = slots.to(a3)
    result = indexer_quant_cache_packed_(x, ids, cache, prefer_grouped=prefer_grouped)
    assert result is None
    assert torch.equal(cache.cpu(), expected)

    if n == 128 and prefer_grouped:
        stream = torch.npu.Stream()
        with torch.npu.stream(stream):
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                indexer_quant_cache_packed_(x, ids, cache, prefer_grouped=True)
            cache.copy_(initial)
            graph.replay()
            assert torch.equal(cache.cpu(), expected)


def test_packed_cache_compatibility(a3):
    x = torch.randn(128, 128, dtype=torch.bfloat16).to(a3)
    slots = torch.arange(128, dtype=torch.int32).to(a3)
    cache = torch.zeros(2, 16640, dtype=torch.uint8, device=a3)
    expected = cache.clone()
    indexer_quant_cache_packed_(x, slots, cache, impl="ascendc")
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
