import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

perf_shape = [(32, 128)]


def generate_data(shape, dtype):
    count, width = shape
    # The model passes singleton page and head axes for both buffers.
    capacity = max(4, 2 * count)
    storage = torch.full((2 * capacity, 1, 1, width), -7, dtype=dtype)
    cache = storage[::2]
    if dtype == torch.bfloat16:
        # Both pending and compressed keys carry one KV head.
        rows = torch.randn((count, 1, width), dtype=dtype)
    else:
        rows = torch.arange(count * width, dtype=dtype).reshape(count, width)
    slots = torch.arange(count + 1, dtype=torch.int64) * 2
    slots[0] = -1
    if count > 1:
        slots[1] = capacity
    return dict(cache=cache, slot_mapping=slots, rows=rows), storage


@pytest.mark.parametrize(
    "shape,dtype",
    [
        pytest.param(
            (32, 128), torch.bfloat16, id="qwen3-8-flash-next-decode-b32-key-d128"
        ),
        pytest.param((32, 3), torch.int64, id="qwen3-8-flash-next-decode-b32-rope-xyz"),
        pytest.param(
            (2048, 128), torch.bfloat16, id="qwen3-8-flash-next-prefill-pooled-k2048"
        ),
        pytest.param((128, 3), torch.int64, id="qwen3-8-flash-next-verify-b32-w4-rope"),
        pytest.param((0, 128), torch.bfloat16, id="edge-no-cache-writes"),
    ],
)
def test_store_valid_slots_only(shape, dtype):
    from sgl_kernel_npu.operators.mem_cache import qsa_store_cache_rows

    kwargs, storage = generate_data(shape, dtype)
    executor = check_accuracy(
        qsa_store_cache_rows,
        kwargs=kwargs,
        mutable_kwargs=("cache",),
        standard={"torch.bfloat16": AccuracyStandard(0, 0)},
    )
    assert (storage[1::2] == -7).all()
    check_performance(executor, enable_perf=shape in perf_shape)


@pytest.mark.extra_checks
def test_reject_row_dtype_different_from_cache():
    from sgl_kernel_npu.operators.mem_cache import qsa_store_cache_rows

    kwargs, _ = generate_data((2, 3), torch.int64)
    kwargs["rows"] = kwargs["rows"].float()
    with pytest.raises(ValueError, match="cache dtype"):
        qsa_store_cache_rows(**kwargs)


@pytest.mark.extra_checks
def test_reject_cache_row_wider_than_128():
    from sgl_kernel_npu.operators.mem_cache import qsa_store_cache_rows

    kwargs, _ = generate_data((1, 129), torch.bfloat16)
    with pytest.raises(ValueError, match="row widths up to 128"):
        qsa_store_cache_rows(**kwargs)
