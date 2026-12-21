"""Compare NPU outputs against an independent CPU FP8 cast."""

import pytest
import torch
import torch_npu  # noqa: F401
from sgl_kernel_npu.operators.quant import (
    fake_quant_compressed_kv,
    fake_quant_compressed_kv_pair,
)


def _gold(x):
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
        ]
    )
    factors = torch.tensor([0, 2**-12, 3 / 1024, 2**-6, 1, 1.0625, 1.1875, 512])
    x = (row * factors[:, None]).to(dtype)
    out = fake_quant_compressed_kv(x.npu(), impl=impl)
    torch.testing.assert_close(out.cpu(), _gold(x), rtol=0, atol=0)


@pytest.mark.parametrize("rows", [0, 1, 17, 257])
@pytest.mark.parametrize("impl", ["triton", "torch_native"])
def test_pair(rows, impl):
    data = torch.randn(rows, 336, dtype=torch.bfloat16)
    k, v = data.npu().split([256, 80], dim=-1)
    outputs = fake_quant_compressed_kv_pair(k, v, impl=impl)
    for actual, src in zip(outputs, data.split([256, 80], dim=-1)):
        torch.testing.assert_close(actual.cpu(), _gold(src), rtol=0, atol=0)


def test_invalid_inputs():
    with pytest.raises(ValueError, match="multiple of 16"):
        fake_quant_compressed_kv(torch.empty(2, 24))
    with pytest.raises(ValueError, match="same device and dtype"):
        fake_quant_compressed_kv_pair(torch.empty(16), torch.empty(16).half())
