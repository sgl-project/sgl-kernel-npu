"""Unit tests for fused NVFP4 compressed-KV fake-quantization operators."""

import pytest
import torch
from sgl_kernel_npu.operators.quant import (
    fake_quant_compressed_kv,
    fake_quant_compressed_kv_pair,
)
from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware

pytestmark = pytest.mark.skipif(
    get_hardware().generation not in {Generation.ARCH22, Generation.ARCH35},
    reason="These operators target arch22 and arch35",
)


@pytest.mark.parametrize("num_tokens", [0, 1, 4, 17, 32, 128])
@pytest.mark.parametrize("hidden_dim", [16, 128, 256, 512, 1024])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_fake_quant_compressed_kv_single(num_tokens, hidden_dim, dtype):
    torch.manual_seed(0)
    x = (
        torch.randn((num_tokens, hidden_dim), device="npu", dtype=dtype)
        if num_tokens > 0
        else torch.empty((0, hidden_dim), device="npu", dtype=dtype)
    )
    ref = fake_quant_compressed_kv(x, impl="torch_native")
    out = fake_quant_compressed_kv(x, impl="triton")
    assert out.shape == ref.shape and out.dtype == ref.dtype
    if num_tokens > 0:
        assert torch.equal(out, ref)


@pytest.mark.parametrize("num_tokens", [0, 1, 4, 32, 128])
@pytest.mark.parametrize("k_dim,v_dim", [(512, 512), (256, 512), (1024, 256)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_fake_quant_compressed_kv_pair(num_tokens, k_dim, v_dim, dtype):
    torch.manual_seed(1)
    k = (
        torch.randn((num_tokens, k_dim), device="npu", dtype=dtype)
        if num_tokens > 0
        else torch.empty((0, k_dim), device="npu", dtype=dtype)
    )
    v = (
        torch.randn((num_tokens, v_dim), device="npu", dtype=dtype)
        if num_tokens > 0
        else torch.empty((0, v_dim), device="npu", dtype=dtype)
    )
    ref_k, ref_v = fake_quant_compressed_kv_pair(k, v, impl="torch_native")
    out_k, out_v = fake_quant_compressed_kv_pair(k, v, impl="triton")
    assert out_k.shape == ref_k.shape and out_v.shape == ref_v.shape
    if num_tokens > 0:
        assert torch.equal(out_k, ref_k)
        assert torch.equal(out_v, ref_v)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_fake_quant_compressed_kv_edge_values(dtype):
    # Zeros, saturation (>448*6), subnormals, and exact FP4 tie-to-even midpoints.
    row_zero = torch.zeros(16, dtype=dtype)
    row_sat = torch.full((16,), 5000.0, dtype=dtype)
    row_sub = torch.full((16,), 1e-5, dtype=dtype)
    row_ties = torch.tensor(
        [
            0.0,
            0.25,
            0.75,
            1.25,
            1.75,
            2.5,
            3.5,
            5.0,
            -0.25,
            -0.75,
            -1.25,
            -1.75,
            -2.5,
            -3.5,
            -5.0,
            6.0,
        ],
        dtype=dtype,
    )
    x = torch.stack([row_zero, row_sat, row_sub, row_ties]).to("npu")
    ref = fake_quant_compressed_kv(x, impl="torch_native")
    out = fake_quant_compressed_kv(x, impl="triton")
    assert torch.equal(out, ref)
