# SPDX-License-Identifier: Apache-2.0
"""Ascend 950 NT projection accuracy and per-operator performance."""

from importlib.util import find_spec

import pytest
import torch

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

# M, N, K. Vocabulary shard, attention/indexer WQ-B and Engram WKV.
bf16_perf_shape = [(1, 16384, 5120), (32, 16384, 5120)]
fp8_perf_shape = [(1, 4096, 1280), (32, 4096, 1280), (128, 25600, 6144)]


@pytest.fixture(autouse=True)
def require_arch35():
    from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware

    if get_hardware().generation != Generation.ARCH35:
        pytest.skip("requires Ascend 950")


@pytest.mark.parametrize("m,n,k", [(0, 128, 256), (7, 128, 256)] + bf16_perf_shape)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_bf16_gemm_nt(m, n, k, dtype):
    from sgl_kernel_npu.operators.matmul import bf16_gemm_nt

    if m and find_spec("deep_gemm") is None:
        pytest.skip("requires DeepGEMM-Ascend")
    x = torch.randn(m, k, dtype=torch.bfloat16, device="npu") * 0.1
    w = torch.randn(n, k, dtype=torch.bfloat16, device="npu") * 0.1
    out = torch.empty(m, n, dtype=dtype, device="npu")
    executor = check_accuracy(
        bf16_gemm_nt,
        (x, w),
        kwargs={"out": out, "out_dtype": dtype},
        mutable_kwargs=("out",),
        standard={"torch.float32": AccuracyStandard(atol=1e-4, rtol=1e-4)},
    )
    check_performance(executor, enable_perf=(m, n, k) in bf16_perf_shape)


def _operand(rows, k):
    data = (torch.randn(rows, k, device="cpu") * 0.1).to(torch.float8_e4m3fn)
    scale = torch.randint(125, 129, (rows, k // 32), dtype=torch.uint8, device="cpu")
    packed = torch.empty_strided(
        (rows, k // 64), (1, rows), dtype=torch.int16, device="npu"
    )
    packed.copy_(scale.view(torch.int16).npu())
    return data.npu(), packed


@pytest.mark.parametrize("m,n,k", [(0, 128, 256), (7, 128, 256)] + fp8_perf_shape)
def test_fp8_gemm_nt(m, n, k):
    from sgl_kernel_npu.operators.matmul import fp8_gemm_nt

    if m and find_spec("deep_gemm") is None:
        pytest.skip("requires DeepGEMM-Ascend")
    executor = check_accuracy(fp8_gemm_nt, (_operand(m, k), _operand(n, k)))
    check_performance(executor, enable_perf=(m, n, k) in fp8_perf_shape)


@pytest.mark.extra_checks
def test_incompatible_buffers():
    from sgl_kernel_npu.operators.matmul import bf16_gemm_nt, fp8_gemm_nt

    x = torch.ones(8, 256, dtype=torch.bfloat16, device="npu")
    with pytest.raises(ValueError, match="out"):
        bf16_gemm_nt(x, x, out=x)
    q, scale = _operand(8, 256)
    with pytest.raises(ValueError, match="MN-major"):
        fp8_gemm_nt((q, scale.contiguous()), (q, scale))
