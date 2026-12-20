"""Check live writes and the reserved row across replay."""

import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

perf_shape = [(128, 128), (128, 512), (768, 512)]


def generate_data(shape, dtype, padded):
    tokens, width = shape
    cache = torch.full((tokens + 65, width), -3, dtype=torch.bfloat16)
    slots = torch.arange(tokens, dtype=dtype) + 65
    if padded:
        slots[::3] = 0
        slots[1::4] = -1
    rows = torch.randn(tokens, width + 8, dtype=cache.dtype)[:, :width]
    return dict(cache=cache, slots=slots, rows=rows)


@pytest.mark.parametrize(
    "shape",
    [
        pytest.param((128, 128), id="index-k"),
        pytest.param((128, 512), id="swa"),
        pytest.param((768, 512), id="verify"),
        pytest.param((1, 512), id="single"),
        pytest.param((0, 128), id="empty"),
        pytest.param((257, 127), id="masked-tail"),
        pytest.param((7, 1024), id="max-width"),
    ],
)
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("padded", [False, True])
def test_store_padded_cache_rows(shape, dtype, padded):
    from sgl_kernel_npu.operators.mem_cache import store_padded_cache_rows

    executor = check_accuracy(
        store_padded_cache_rows,
        kwargs=generate_data(shape, dtype, padded),
        mutable_kwargs=("cache",),
        standard={"torch.bfloat16": AccuracyStandard(0, 0)},
    )
    check_performance(
        executor, enable_perf=shape in perf_shape and dtype == torch.int32 and padded
    )


@pytest.mark.parametrize("impl", ["triton", "torch_native"])
def test_reserved_row_is_not_a_page(impl):
    from sgl_kernel_npu.operators.mem_cache import store_padded_cache_rows

    cache = torch.full((129, 128), -3, dtype=torch.bfloat16)
    slots = torch.tensor([1, 64, 0, -1, 128, 0, 63], dtype=torch.int64)
    rows = torch.randn(7, 136, dtype=cache.dtype)[:, :128]
    expected = cache.clone()
    expected[0].zero_()
    for row, slot in [(0, 1), (1, 64), (4, 128), (6, 63)]:
        expected[slot].copy_(rows[row])
    assert store_padded_cache_rows(cache, slots, rows, impl=impl) is None
    torch.testing.assert_close(cache, expected, rtol=0, atol=0)


@pytest.mark.parametrize("impl", ["triton", "torch_native"])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize(
    "shape,padded",
    [((0, 128), False), ((1, 128), False), ((257, 127), True), ((768, 128), True)],
)
def test_paired_slots(impl, dtype, shape, padded):
    from sgl_kernel_npu.operators.mem_cache import store_padded_cache_rows

    data = generate_data(shape, dtype, padded)
    cache = data["cache"]
    paired = cache.new_full((2 * cache.shape[0], cache.shape[1]), -5)
    inputs = data["rows"].cpu()
    host = cache.cpu().clone()
    host_pairs = paired.cpu().clone()
    for slot, value in zip(data["slots"].cpu().tolist(), inputs):
        if slot <= 0:
            host[0].zero_()
            host_pairs[:2].zero_()
        else:
            host[slot].copy_(value)
            host_pairs[2 * slot : 2 * slot + 2].copy_(value)
    store_padded_cache_rows(**data, paired_cache=paired, impl=impl)
    torch.testing.assert_close(cache.cpu(), host, rtol=0, atol=0)
    torch.testing.assert_close(paired.cpu(), host_pairs, rtol=0, atol=0)


def test_reject_invalid_inputs():
    from sgl_kernel_npu.operators.mem_cache import store_padded_cache_rows

    cache = torch.zeros(8, 128, dtype=torch.bfloat16)
    rows = torch.zeros(4, 128, dtype=cache.dtype)
    slots = torch.arange(4, dtype=torch.int32)
    with pytest.raises(TypeError, match="bfloat16"):
        store_padded_cache_rows(cache, slots, rows.float())
    with pytest.raises(TypeError, match="slots"):
        store_padded_cache_rows(cache, slots.float(), rows)
    with pytest.raises(ValueError, match="slots"):
        store_padded_cache_rows(cache, slots[::2], rows[:2])
    with pytest.raises(ValueError, match="rows"):
        store_padded_cache_rows(cache, slots, rows[:2])
    with pytest.raises(ValueError, match="stride"):
        store_padded_cache_rows(cache, slots, rows.t().contiguous().t())
    with pytest.raises(ValueError, match="cache"):
        store_padded_cache_rows(cache[::2], slots, rows)
    with pytest.raises(ValueError, match="width"):
        store_padded_cache_rows(cache.new_empty(8, 1025), slots, rows)
    paired = cache.new_full((16, 128), -5)
    for invalid in (paired[:8], paired[:-1], cache.new_empty(16, 256)[:, ::2]):
        with pytest.raises(ValueError, match="paired_cache"):
            store_padded_cache_rows(cache, slots, rows, paired_cache=invalid)
    with pytest.raises(TypeError, match="paired_cache"):
        store_padded_cache_rows(cache, slots, rows, paired_cache=paired.float())
    with pytest.raises(ValueError, match="separate storage"):
        store_padded_cache_rows(paired[:8], slots, rows, paired_cache=paired)
    with pytest.raises(ValueError, match="separate storage"):
        store_padded_cache_rows(cache, slots, paired[1:5], paired_cache=paired)
    assert (paired == -5).all().item()


@pytest.mark.extra_checks
@pytest.mark.parametrize("paired", [False, True])
def test_padded_cache_graph_replay(paired):
    from sgl_kernel_npu.operators.mem_cache import store_padded_cache_rows

    data = generate_data((257, 128), torch.int64, False)
    if paired:
        data["paired_cache"] = data["cache"].repeat_interleave(2, dim=0)
    for warmup in range(3):
        store_padded_cache_rows(**data)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        store_padded_cache_rows(**data)
    for trailing in [0, 1, -1, 321]:
        data["slots"][-1] = trailing
        data["rows"].add_(1)
        data["cache"].fill_(-3)
        if paired:
            data["paired_cache"].fill_(-3)
        expected = data["cache"].clone()
        store_padded_cache_rows(
            expected, data["slots"], data["rows"], impl="torch_native"
        )
        graph.replay()
        torch.npu.synchronize()
        torch.testing.assert_close(data["cache"], expected, rtol=0, atol=0)
        if paired:
            torch.testing.assert_close(
                data["paired_cache"],
                expected.repeat_interleave(2, dim=0),
                rtol=0,
                atol=0,
            )
