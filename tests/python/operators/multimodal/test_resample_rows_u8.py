# SPDX-License-Identifier: Apache-2.0

import pytest

torch = pytest.importorskip("torch")
from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.common import (
    get_skip_acc_check,
    get_test_impls,
    require_test_impl,
)
from tests.python.utils.performance import check_performance

_PIL_PRECISION_BITS = 22
# 2400 x 1700 RGB -> 1540 x 1092. The horizontal pass uses transposed RGB.
# Each tuple is (input rows, flattened columns, taps, output rows).
perf_shape = [(2400, 1700 * 3, 7, 1540), (1700, 1540 * 3, 7, 1092)]


def _check_resample(x, indices, weights, bits, profile=False):
    from sgl_kernel_npu.operators.multimodal import resample_rows_u8

    executor = check_accuracy(
        resample_rows_u8,
        args=(x, indices, weights),
        kwargs={"precision_bits": bits},
    )
    check_performance(executor, enable_perf=profile)


@pytest.mark.parametrize(
    "width",
    [
        pytest.param(1, id="single-column"),
        pytest.param(2048, id="full-tile"),
        pytest.param(2049, id="tile-plus-one"),
        pytest.param(3 * 1540, id="rgb-1540"),
    ],
)
@pytest.mark.extra_checks
def test_resample_index_clamping(width):
    x = torch.randint(0, 256, (5, width), dtype=torch.uint8)
    indices = torch.tensor([[-1, 1, 2, 3], [1, 2, 3, 5]], dtype=torch.int32)
    weights = torch.tensor([[3, 1, -1, 0], [-1, 1, 3, 2]], dtype=torch.int32)
    _check_resample(x, indices, weights, bits=1)


def _generate_resample_data(shape):
    height, width, taps, rows = shape
    torch.npu.manual_seed(42)
    x = torch.randint(0, 256, (height, width), dtype=torch.uint8)
    indices = torch.randint(0, height, (taps, rows), dtype=torch.int32)
    # Bound the signed sum including the rounding bias to fit int32.
    limit = (1 << _PIL_PRECISION_BITS) // taps
    weights = torch.randint(-limit, limit, (taps, rows), dtype=torch.int32)
    return x, indices, weights


@pytest.mark.parametrize(
    "shape", perf_shape, ids=["horizontal-2400-to-1540", "vertical-1700-to-1092"]
)
def test_resample_rows_u8(shape):
    _check_resample(
        *_generate_resample_data(shape), bits=_PIL_PRECISION_BITS, profile=True
    )


@pytest.mark.extra_checks
def test_resample_dynamic_filter():
    # Reuse one specialization across changes in both the grid and tap count.
    for shape in [(7, 2049, 4, 9), (19, 63, 8, 5), (3, 2048, 2, 6)]:
        _check_resample(*_generate_resample_data(shape), bits=_PIL_PRECISION_BITS)


@pytest.mark.extra_checks
def test_resample_invalid_precision():
    from sgl_kernel_npu.operators.multimodal import resample_rows_u8

    impl, _ = get_test_impls()
    x = torch.ones((1, 1), dtype=torch.uint8)
    indices = torch.zeros_like(x, dtype=torch.int32)
    for bits in (0, 32, True, 22.0):
        with pytest.raises(ValueError, match="precision_bits"):
            resample_rows_u8(x, indices, indices, precision_bits=bits, impl=impl)


def test_resample_rounding_and_saturation():
    from sgl_kernel_npu.operators.multimodal import resample_rows_u8

    if get_skip_acc_check():
        pytest.skip("accuracy checks disabled")
    impl, _ = get_test_impls()
    require_test_impl(resample_rows_u8, impl)
    # One source pixel with unit value turns weights into test accumulators.
    bits = _PIL_PRECISION_BITS
    half = 1 << (bits - 1)
    weights = torch.tensor(
        [[-half * 3, half - 1, half, half + 1, 511 * half]], dtype=torch.int32
    )
    x = torch.ones((1, 1), dtype=torch.uint8)
    actual = resample_rows_u8(
        x, torch.zeros_like(weights), weights, precision_bits=bits, impl=impl
    )
    assert actual.flatten().tolist() == [0, 0, 1, 1, 255]
