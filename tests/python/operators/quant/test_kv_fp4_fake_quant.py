"""Unit tests for fused NVFP4 compressed-KV fake-quantization operators.

Bit-exact IEEE round-to-nearest-even E4M3FN scale + FP4 E2M1 quantization.
Core shapes run by default with shared accuracy/performance helpers; wider
sweeps and error checks run under ``-m extra_checks``.
"""

import pytest
import torch
from sgl_kernel_npu.operators.quant import (
    fake_quant_compressed_kv,
    fake_quant_compressed_kv_pair,
)
from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

pytestmark = pytest.mark.skipif(
    get_hardware().generation not in {Generation.ARCH22, Generation.ARCH35},
    reason="These operators target arch22 and arch35",
)

EXACT_STANDARD = {
    "torch.bfloat16": AccuracyStandard(atol=0.0, rtol=0.0),
    "torch.float16": AccuracyStandard(atol=0.0, rtol=0.0),
    "torch.float32": AccuracyStandard(atol=0.0, rtol=0.0),
}

SINGLE_PERF_SHAPES = {(32, 512), (128, 512)}
PAIR_PERF_SHAPES = {(32, 512, 512), (128, 512, 512)}


def _make_tensor(num_tokens, dim, dtype, seed):
    torch.manual_seed(seed)
    return (
        torch.randn((num_tokens, dim), dtype=dtype)
        if num_tokens > 0
        else torch.empty((0, dim), dtype=dtype)
    )


@pytest.mark.parametrize(
    "num_tokens,hidden_dim,dtype",
    [
        pytest.param(32, 512, torch.bfloat16, id="qsa-decode-b32-d512-bf16"),
        pytest.param(128, 512, torch.bfloat16, id="qsa-prefill-t128-d512-bf16"),
        pytest.param(128, 1024, torch.float16, id="qsa-prefill-t128-d1024-fp16"),
        pytest.param(1, 128, torch.bfloat16, id="edge-single-row-d128-bf16"),
        pytest.param(17, 256, torch.float16, id="edge-odd-rows-t17-d256-fp16"),
        pytest.param(0, 512, torch.bfloat16, id="edge-empty-t0-d512-bf16"),
        pytest.param(4, 16, torch.float32, id="edge-min-block-d16-fp32"),
    ],
)
def test_fake_quant_compressed_kv_single(num_tokens, hidden_dim, dtype):
    x = _make_tensor(num_tokens, hidden_dim, dtype, seed=0)
    saved = x.clone()
    executor = check_accuracy(
        fake_quant_compressed_kv, args=(x,), standard=EXACT_STANDARD
    )
    assert torch.equal(x, saved)
    check_performance(
        executor,
        enable_perf=(num_tokens, hidden_dim) in SINGLE_PERF_SHAPES
        and dtype == torch.bfloat16,
    )


@pytest.mark.parametrize(
    "num_tokens,k_dim,v_dim,dtype",
    [
        pytest.param(
            32, 512, 512, torch.bfloat16, id="qsa-decode-pair-b32-512x512-bf16"
        ),
        pytest.param(
            128, 512, 512, torch.bfloat16, id="qsa-prefill-pair-t128-512x512-bf16"
        ),
        pytest.param(
            4, 256, 512, torch.float16, id="edge-asymmetric-pair-t4-256x512-fp16"
        ),
        pytest.param(
            1, 1024, 256, torch.bfloat16, id="edge-single-row-pair-1024x256-bf16"
        ),
        pytest.param(0, 512, 512, torch.bfloat16, id="edge-empty-pair-t0-bf16"),
    ],
)
def test_fake_quant_compressed_kv_pair(num_tokens, k_dim, v_dim, dtype):
    k = _make_tensor(num_tokens, k_dim, dtype, seed=1)
    v = _make_tensor(num_tokens, v_dim, dtype, seed=2)
    saved_k, saved_v = k.clone(), v.clone()
    executor = check_accuracy(
        fake_quant_compressed_kv_pair, args=(k, v), standard=EXACT_STANDARD
    )
    assert torch.equal(k, saved_k) and torch.equal(v, saved_v)
    check_performance(
        executor,
        enable_perf=(num_tokens, k_dim, v_dim) in PAIR_PERF_SHAPES
        and dtype == torch.bfloat16,
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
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
    x = torch.stack([row_zero, row_sat, row_sub, row_ties])
    check_accuracy(fake_quant_compressed_kv, args=(x,), standard=EXACT_STANDARD)


@pytest.mark.extra_checks
@pytest.mark.parametrize("num_tokens", [0, 1, 4, 17, 32, 128], ids=lambda n: f"t{n}")
@pytest.mark.parametrize("hidden_dim", [16, 128, 256, 512, 1024], ids=lambda d: f"d{d}")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_fake_quant_compressed_kv_single_sweep(num_tokens, hidden_dim, dtype):
    x = _make_tensor(num_tokens, hidden_dim, dtype, seed=0)
    check_accuracy(fake_quant_compressed_kv, args=(x,), standard=EXACT_STANDARD)


@pytest.mark.extra_checks
@pytest.mark.parametrize("num_tokens", [0, 1, 4, 32, 128], ids=lambda n: f"t{n}")
@pytest.mark.parametrize(
    "k_dim,v_dim",
    [(512, 512), (256, 512), (1024, 256)],
    ids=["512x512", "256x512", "1024x256"],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_fake_quant_compressed_kv_pair_sweep(num_tokens, k_dim, v_dim, dtype):
    k = _make_tensor(num_tokens, k_dim, dtype, seed=1)
    v = _make_tensor(num_tokens, v_dim, dtype, seed=2)
    check_accuracy(fake_quant_compressed_kv_pair, args=(k, v), standard=EXACT_STANDARD)


@pytest.mark.extra_checks
def test_fake_quant_compressed_kv_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="divisible by 16"):
        fake_quant_compressed_kv(
            torch.randn(4, 20, dtype=torch.bfloat16), impl="triton"
        )
    with pytest.raises(ValueError, match="dtype"):
        fake_quant_compressed_kv(torch.zeros(4, 16, dtype=torch.int32), impl="triton")
    with pytest.raises(ValueError, match="same dtype"):
        fake_quant_compressed_kv_pair(
            torch.randn(4, 16, dtype=torch.bfloat16),
            torch.randn(4, 16, dtype=torch.float16),
            impl="triton",
        )
