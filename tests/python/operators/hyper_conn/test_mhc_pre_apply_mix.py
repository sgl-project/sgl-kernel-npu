"""mHC pre-mix collapse accuracy through the public hyper_conn API."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_npu")

import sgl_kernel_npu  # noqa: F401
from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

perf_shape = [(2048, 5120)]
standard = {
    "torch.bfloat16": AccuracyStandard(atol=0.02, rtol=0.02),
}


def generate_data(rows, hidden=5120, streams=4, seed=31):
    torch.npu.manual_seed(seed)
    streams_tensor = torch.randn(rows, streams, hidden, dtype=torch.bfloat16)
    mix = torch.randn(rows, streams, dtype=torch.float32).softmax(-1).contiguous()
    return streams_tensor, mix


@pytest.mark.parametrize(
    "shape",
    [
        pytest.param((2048, 5120), id="deepseek-v41-prefill-hc4-h5120"),
        pytest.param((7, 128), id="edge-odd-rows-min-width"),
        pytest.param((0, 5120), id="edge-zero-rows"),
    ],
)
def test_mhc_pre_apply_mix(shape):
    from sgl_kernel_npu.operators.hyper_conn import (
        mhc_pre_apply_mix,
        mhc_pre_apply_mix_available,
    )

    if not mhc_pre_apply_mix_available():
        pytest.skip("requires ARCH35 and tile_kernels.mhc.mhc_pre_apply_mix_fwd")

    streams_tensor, mix = generate_data(*shape)
    executor = check_accuracy(
        mhc_pre_apply_mix,
        args=(streams_tensor, mix),
        standard=standard,
    )
    check_performance(executor, enable_perf=shape in perf_shape)


def test_mhc_pre_apply_mix_rejects_bad_mix_dtype():
    from sgl_kernel_npu.operators.hyper_conn import mhc_pre_apply_mix

    streams_tensor = torch.randn(2, 4, 128, dtype=torch.bfloat16)
    mix = torch.randn(2, 4, dtype=torch.bfloat16)
    with pytest.raises(TypeError, match="FP32"):
        mhc_pre_apply_mix(streams_tensor, mix, impl="torch_native")
