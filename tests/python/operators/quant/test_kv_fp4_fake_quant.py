"""Tests for QSA compressed-KV block-16 FP4 fake quantization CCE operator."""

import pytest
import torch
import torch_npu  # noqa: F401
from sgl_kernel_npu.operators.quant import (
    fake_quant_compressed_kv,
    fake_quant_compressed_kv_pair,
)
from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware

_IS_ARCH35 = get_hardware().generation == Generation.ARCH35
_HAS_CCE = hasattr(torch.ops, "cce") and hasattr(torch.ops.cce, "kv_fp4_fake_quant")


@pytest.mark.skipif(
    not (_IS_ARCH35 and _HAS_CCE), reason="Requires Ascend 950 (arch35) CCE build"
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("shape", [(1, 512), (4, 512), (8, 512), (64, 512), (2048, 512)])
def test_fake_quant_compressed_kv_bit_exact(dtype, shape):
    torch.manual_seed(0)
    x = torch.randn(shape, device="npu", dtype=dtype) * 2.5
    # Include subnormal-scale and zero blocks
    x[0, :16] = 0.0
    if shape[1] >= 48:
        x[0, 16:32] *= 1e-3
        x[0, 32:48] *= 500.0
    ref = fake_quant_compressed_kv(x, impl="torch_native")
    out = fake_quant_compressed_kv(x, impl="cce")
    assert torch.equal(out, ref), (
        f"Mismatch for {dtype} {shape}: max_diff={(out.float() - ref.float()).abs().max().item()}"
    )


@pytest.mark.skipif(
    not (_IS_ARCH35 and _HAS_CCE), reason="Requires Ascend 950 (arch35) CCE build"
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("rows", [0, 1, 4, 64, 2048])
def test_fake_quant_compressed_kv_pair_bit_exact(dtype, rows):
    torch.manual_seed(1)
    k = torch.randn((rows, 512), device="npu", dtype=dtype)
    v = torch.randn((rows, 512), device="npu", dtype=dtype)
    rk, rv = fake_quant_compressed_kv_pair(k, v, impl="torch_native")
    ck, cv = fake_quant_compressed_kv_pair(k, v, impl="auto")
    assert torch.equal(ck, rk)
    assert torch.equal(cv, rv)
