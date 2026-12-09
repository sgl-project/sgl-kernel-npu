import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.performance import check_performance

perf_shape = [(32, 4)]


def generate_data(shape):
    count, ratio = shape
    slots = max(1, count * ratio)
    keys = torch.randn((slots, 1, 128), dtype=torch.bfloat16)
    positions = torch.arange(3 * slots, dtype=torch.int64).reshape(3, slots).T
    # Interleave the groups so a contiguous four-slot read would pool the wrong keys.
    groups = torch.arange(count * ratio, dtype=torch.int32).reshape(ratio, count).T
    return keys, positions, groups


@pytest.mark.parametrize(
    "shape",
    [
        pytest.param((32, 4), id="qwen3-8-flash-next-prefill-t128-g32-d128"),
        pytest.param((0, 4), id="edge-no-completed-block"),
    ],
)
def test_pool_keys_and_take_first_slots_position(shape):
    from sgl_kernel_npu.operators.indexer import qsa_compress_group_slots

    executor = check_accuracy(qsa_compress_group_slots, args=generate_data(shape))
    check_performance(executor, enable_perf=shape in perf_shape)


def test_require_four_slots_per_group():
    from sgl_kernel_npu.operators.indexer import qsa_compress_group_slots

    with pytest.raises(ValueError, match="rows, 4"):
        qsa_compress_group_slots(*generate_data((1, 3)))
