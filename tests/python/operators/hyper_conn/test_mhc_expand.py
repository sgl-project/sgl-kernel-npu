"""mHC stream expansion accuracy through the public hyper_conn API."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_npu")

import sgl_kernel_npu  # noqa: F401
from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

perf_shape = [(2048, 5120)]
standard = {
    "torch.bfloat16": AccuracyStandard(atol=0, rtol=0),
}


def generate_data(rows, hidden=5120, seed=31):
    torch.npu.manual_seed(seed)
    return torch.randn(rows, hidden, dtype=torch.bfloat16)


@pytest.mark.parametrize(
    "shape",
    [
        pytest.param((2048, 5120), id="deepseek-v41-prefill-hc4-h5120"),
        pytest.param((7, 128), id="edge-odd-rows-min-width"),
        pytest.param((0, 5120), id="edge-zero-rows"),
    ],
)
def test_mhc_expand(shape):
    from sgl_kernel_npu.operators.hyper_conn import mhc_expand, mhc_expand_available

    if not mhc_expand_available():
        pytest.skip("requires ARCH35 and tile_kernels.mhc.expand_to_mhc_fwd")

    x = generate_data(*shape)
    executor = check_accuracy(mhc_expand, args=(x, 4), standard=standard)
    check_performance(executor, enable_perf=shape in perf_shape)


def test_mhc_expand_rejects_bad_dtype():
    from sgl_kernel_npu.operators.hyper_conn import mhc_expand

    x = torch.randn(2, 128, dtype=torch.float32)
    with pytest.raises(TypeError, match="BF16"):
        mhc_expand(x, 4, impl="torch_native")
