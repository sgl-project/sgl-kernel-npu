import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.performance import check_performance

perf_shape = [(2048, 4)]


def generate_data(shape, *, packed=False):
    count, ratio = shape
    slots = max(1, count * ratio)
    if packed:
        # Prefill reads K from the last head of [T, 5, 128] projected QK.
        keys = torch.randn((slots, 5, 128), dtype=torch.bfloat16)[:, 4:]
        positions = torch.arange(3 * slots, dtype=torch.int64).reshape(slots, 3)
        groups = torch.arange(count * ratio, dtype=torch.int64).reshape(count, ratio)
        return keys, positions, groups
    keys = torch.randn((slots, 1, 128), dtype=torch.bfloat16)
    positions = torch.arange(3 * slots, dtype=torch.int64).reshape(3, slots).T
    # Interleave the groups so a contiguous four-slot read would pool the wrong keys.
    groups = torch.arange(count * ratio, dtype=torch.int32).reshape(ratio, count).T
    return keys, positions, groups


@pytest.mark.parametrize(
    "shape,packed",
    [
        pytest.param((2048, 4), True, id="qwen3-8-flash-next-prefill-t8192-g2048"),
        pytest.param((128, 4), False, id="qwen3-8-flash-next-verify-b32-w4-ring"),
        pytest.param((13, 4), False, id="odd-tail-chunk-boundary-g13"),
        pytest.param((525, 4), True, id="multi-wave-non-aligned-g525"),
        pytest.param((0, 4), False, id="edge-no-completed-block"),
    ],
)
def test_pool_keys_and_take_first_slots_position(shape, packed):
    from sgl_kernel_npu.operators.indexer import qsa_compress_group_slots

    executor = check_accuracy(
        qsa_compress_group_slots, args=generate_data(shape, packed=packed)
    )
    check_performance(executor, enable_perf=shape in perf_shape)


def test_large_group_count_exceeding_65535_grid_limit():
    from sgl_kernel_npu.operators.indexer import qsa_compress_group_slots

    # 65,537 groups (> Ascend 65,535 grid dim limit) reusing a compact cache.
    slots = 1024
    count = 65537
    keys = torch.randn((slots, 1, 128), dtype=torch.bfloat16)
    positions = torch.arange(3 * slots, dtype=torch.int64).reshape(slots, 3)
    groups = torch.randint(0, slots, (count, 4), dtype=torch.int32)
    check_accuracy(qsa_compress_group_slots, args=(keys, positions, groups))


def test_non_unit_key_col_stride():
    from sgl_kernel_npu.operators.indexer import qsa_compress_group_slots

    slots = 64
    count = 19
    keys = torch.randn((slots, 256), dtype=torch.bfloat16)[:, ::2]
    assert keys.stride(1) == 2
    positions = torch.arange(3 * slots, dtype=torch.int64).reshape(slots, 3)
    groups = torch.randint(0, slots, (count, 4), dtype=torch.int64)
    check_accuracy(qsa_compress_group_slots, args=(keys, positions, groups))


@pytest.mark.extra_checks
def test_require_four_slots_per_group():
    from sgl_kernel_npu.operators.indexer import qsa_compress_group_slots

    with pytest.raises(ValueError, match="rows, 4"):
        qsa_compress_group_slots(*generate_data((1, 3)))


@pytest.mark.extra_checks
def test_reject_empty_keys_with_nonempty_groups():
    from sgl_kernel_npu.operators.indexer import qsa_compress_group_slots

    keys = torch.empty((0, 1, 128), dtype=torch.bfloat16)
    positions = torch.empty((0, 3), dtype=torch.int64)
    groups = torch.zeros((1, 4), dtype=torch.int32)
    with pytest.raises(ValueError, match="keys must be non-empty"):
        qsa_compress_group_slots(keys, positions, groups)
