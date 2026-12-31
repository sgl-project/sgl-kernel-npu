"""mHC fused boundary accuracy through the public hyper_conn API."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_npu")

import sgl_kernel_npu  # noqa: F401
from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

perf_shape = [(4, 5120)]
standard = {
    "torch.bfloat16": AccuracyStandard(atol=0.03, rtol=0.03),
    "torch.float32": AccuracyStandard(atol=1e-3, rtol=1e-3),
}


def generate_data(rows, hidden=5120, streams=4, seed=31):
    torch.npu.manual_seed(seed)
    width = streams * (streams + 2)
    x = torch.randn(rows, hidden, dtype=torch.bfloat16)
    residual = torch.randn(rows, streams, hidden, dtype=torch.bfloat16)
    pre = torch.sigmoid(torch.randn(rows, streams, dtype=torch.float32))
    post = 2 * torch.sigmoid(torch.randn(rows, streams, dtype=torch.float32))
    comb = torch.randn(rows, streams, streams, dtype=torch.float32).softmax(-1)
    fn = torch.randn(width, streams * hidden, dtype=torch.float32) * 0.01
    scale = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32)
    base = torch.randn(width, dtype=torch.float32) * 0.05
    weight = torch.randn(hidden, dtype=torch.bfloat16) * 0.1
    return x, residual, pre, post, comb, fn, scale, base, weight


@pytest.mark.parametrize(
    "rows",
    [
        pytest.param(4, id="production-h5120-streams4"),
        pytest.param(1, id="edge-single-row"),
        pytest.param(7, id="edge-odd-rows"),
    ],
)
def test_mhc_mega_boundary(rows):
    from sgl_kernel_npu.operators.hyper_conn import (
        mhc_mega_boundary,
        mhc_mega_boundary_available,
    )

    if not mhc_mega_boundary_available(torch.device("npu", torch.npu.current_device())):
        pytest.skip("requires ARCH35, DeepGEMM-Ascend mega_mhc and 32 AI cores")

    args = generate_data(rows)
    executor = check_accuracy(
        mhc_mega_boundary,
        args=(*args, 1e-6, 1e-6, 1e-6, 20),
        standard=standard,
    )
    check_performance(executor, enable_perf=rows in perf_shape)


def test_mhc_mega_boundary_rejects_mismatched_shapes():
    from sgl_kernel_npu.operators.hyper_conn import mhc_mega_boundary

    args = list(generate_data(2))
    args[0] = torch.randn(2, 128, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="residual must have shape"):
        mhc_mega_boundary(*args, 1e-6, 1e-6, 1e-6, 20, impl="torch_native")
