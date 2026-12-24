"""Accuracy and performance checks for engram.fused_weight."""

import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.performance import check_performance

PERF_SHAPES = {(4, 5120)}


def generate_data(shape, dtype):
    torch.manual_seed(42)
    return (
        torch.randn(shape, dtype=dtype),
        torch.randn(shape, dtype=dtype),
    )


@pytest.mark.parametrize(
    "shape",
    [
        pytest.param((4, 5120), id="dsv41-engram"),
        pytest.param((4, 1024), id="edge-width-1024"),
        pytest.param((1, 128), id="edge-single-row"),
        pytest.param((4, 4096), id="edge-width-4096"),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_fused_weight(shape, dtype):
    from sgl_kernel_npu.operators.engram import fused_weight

    args = generate_data(shape, dtype)
    executor = check_accuracy(fused_weight, args=args)
    check_performance(
        executor,
        enable_perf=shape in PERF_SHAPES and dtype == torch.bfloat16,
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_fused_weight_zero_and_large(dtype):
    from sgl_kernel_npu.operators.engram import fused_weight

    a = torch.zeros((4, 5120), dtype=dtype)
    b = torch.ones((4, 5120), dtype=dtype)
    executor = check_accuracy(fused_weight, args=(a, b))
    assert executor.accuracy_checked

    a = torch.full((4, 5120), 1e4, dtype=dtype)
    b = torch.full((4, 5120), -1e-4, dtype=dtype)
    check_accuracy(fused_weight, args=(a, b))


@pytest.mark.extra_checks
def test_fused_weight_invalid_inputs():
    from sgl_kernel_npu.operators.engram import fused_weight

    x = torch.ones((4, 5120), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="shape"):
        fused_weight(x, torch.ones((4, 4096), dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="dtype"):
        fused_weight(x, torch.ones((4, 5120), dtype=torch.float32))
    with pytest.raises(ValueError, match="contiguous"):
        fused_weight(x, x.t().contiguous().t())
