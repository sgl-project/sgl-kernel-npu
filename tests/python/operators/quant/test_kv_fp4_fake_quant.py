"""Compare NPU outputs against an independent CPU FP8 cast."""

import pytest
import torch
from sgl_kernel_npu.operators.quant import (
    fake_quant_compressed_kv,
    fake_quant_compressed_kv_pair,
)

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard


def generate_data(rows, pair):
    # QSA compressed KV, with a separate allocation for each input.
    return tuple(
        torch.randn(rows, 512, dtype=torch.bfloat16, device="npu")
        for _ in range(2 if pair else 1)
    )


@pytest.mark.parametrize("rows", [32, 128])
@pytest.mark.parametrize("pair", [False, True])
def test_compressed_kv(rows, pair):
    op = fake_quant_compressed_kv_pair if pair else fake_quant_compressed_kv
    args = generate_data(rows, pair)
    saved = tuple(x.clone() for x in args)
    executor = check_accuracy(
        op, args=args, standard={"torch.bfloat16": AccuracyStandard(atol=0, rtol=0)}
    )
    for x, original in zip(args, saved):
        assert torch.equal(x, original)
    check_performance(executor, enable_perf=False)


def _gold(x):
    # Keep the independent FP8 cast on CPU even under the NPU default device.
    x = x.cpu()
    blocks = x.float().reshape(-1, 16)
    scale = (blocks.abs().amax(1, keepdim=True) * (1.0 / 6.0)).clamp(2**-9, 448)
    scale = scale.to(torch.float8_e4m3fn).float()
    a = (blocks.abs() / scale).clamp_max(6)
    step = torch.where(a < 2, 0.5, torch.where(a < 4, 1.0, 2.0))
    y = blocks.sign() * torch.round(a / step) * step * scale
    return y.reshape(x.shape).to(x.dtype)


@pytest.mark.parametrize("impl", ["auto", "triton", "torch_native"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_boundaries(impl, dtype):
    row = torch.tensor(
        [
            0,
            0.25,
            0.75,
            1.25,
            1.75,
            2.5,
            3.5,
            5,
            6,
            -0.25,
            -0.75,
            -1.25,
            -1.75,
            -2.5,
            -3.5,
            -5,
        ],
        device="cpu",
    )
    factors = torch.tensor(
        [0, 2**-12, 3 / 1024, 2**-6, 1, 1.0625, 1.1875, 512], device="cpu"
    )
    x = (row * factors[:, None]).to(dtype)
    out = fake_quant_compressed_kv(x.npu(), impl=impl)
    torch.testing.assert_close(out.cpu(), _gold(x), rtol=0, atol=0)


@pytest.mark.parametrize("rows", [0, 1, 17, 257])
@pytest.mark.parametrize("impl", ["triton", "torch_native"])
def test_pair(rows, impl):
    data = torch.randn(rows, 336, dtype=torch.bfloat16, device="cpu")
    k, v = data.npu().split([256, 80], dim=-1)
    outputs = fake_quant_compressed_kv_pair(k, v, impl=impl)
    assert isinstance(outputs, tuple) and len(outputs) == 2
    for actual, src in zip(outputs, data.split([256, 80], dim=-1)):
        torch.testing.assert_close(actual.cpu(), _gold(src), rtol=0, atol=0)


def test_invalid_inputs():
    with pytest.raises(ValueError, match="multiple of 16"):
        fake_quant_compressed_kv(torch.empty(2, 24))
    with pytest.raises(ValueError, match="same device and dtype"):
        fake_quant_compressed_kv_pair(
            torch.empty(16, device="npu"), torch.empty(16, device="npu").half()
        )
    with pytest.raises(ValueError, match="NPU"):
        fake_quant_compressed_kv(torch.empty(16, device="cpu"))
    with pytest.raises(TypeError, match="torch.Tensor"):
        fake_quant_compressed_kv(None)
