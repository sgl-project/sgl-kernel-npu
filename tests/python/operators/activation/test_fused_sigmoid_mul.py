"""Public-interface tests for the Qwen3.5 attention output gate.

In SGLang (sglang/srt/models/qwen3_5.py),
Qwen3_5AttentionDecoderLayer.self_attention applies the gate before the
output projection on NPU. Qwen3.5-27B (dense) and Qwen3.5-35B-A3B (MoE)
provide the model-based widths: local query heads times head dimension.
Token counts are synthetic decode and prefill scenarios.

ERNIE 5.5 Flash additionally calls the CUDA kernel with ``round_sigmoid=True``
to match two-op torch gating in the gate's dtype (see
sglang/srt/models/ernie55.py). These tests cover that keyword-only option.
"""

import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import assert_accuracy, check_accuracy
from tests.python.utils.common import (
    get_skip_acc_check,
    get_test_impls,
    require_test_impl,
)
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

# Preserve the legacy tolerances, including its stricter BF16 threshold.
STANDARDS = {
    "torch.float32": AccuracyStandard(atol=1e-5, rtol=1e-5),
    "torch.float16": AccuracyStandard(atol=1e-3, rtol=1e-3),
    "torch.bfloat16": AccuracyStandard(atol=1.6e-2, rtol=1.6e-2),
}
DTYPES = [torch.float32, torch.float16, torch.bfloat16]
perf_shape = [
    (1, 4096),
    (32, 3584),
    (128, 5120),
    (1, 6144),
    (4096, 4096),
    (4096, 6144),
]

# ERNIE 5.5 Flash production attention output-gate widths (TP1): HCA gate is
# o_groups(8) * o_lora_rank(1024) = 8192, MLA gate is
# hybrid_mla_num_attention_heads(64) * v_head_dim(256) = 16384. Token counts
# are synthetic decode/batch scenarios. Monitored with round_sigmoid=True at
# BF16 in test_fused_sigmoid_mul_round_sigmoid.
ERNIE_ROUND_SIGMOID_PERF_SHAPES = {
    (1, 8192),
    (128, 8192),
    (1, 16384),
    (128, 16384),
}


ROUND_SIGMOID_PARAMS = [
    pytest.param(
        False,
        id="round_sigmoid-false",
        marks=pytest.mark.extra_checks,
    ),
    pytest.param(True, id="round_sigmoid-true"),
]


def _parametrize_round_sigmoid(func):
    """Parametrize a test over round_sigmoid=False (extra checks) and True."""
    return pytest.mark.parametrize("round_sigmoid", ROUND_SIGMOID_PARAMS)(func)


def generate_test_data(shape, dtype, gate_dtype=None):
    torch.npu.manual_seed(42)
    if gate_dtype is None:
        gate_dtype = dtype
    return torch.randn(shape, dtype=dtype), torch.randn(shape, dtype=gate_dtype)


def generate_strided_gate_data(shape, dtype, gate_dtype=None, offset=8, padding=16):
    """Build a gate view over tail columns of a wider row-major buffer."""
    torch.npu.manual_seed(42)
    if gate_dtype is None:
        gate_dtype = dtype
    rows, width = shape
    x = torch.randn(shape, dtype=dtype)
    base = torch.randn((rows, width + offset + padding), dtype=gate_dtype)
    gate = base[:, offset : offset + width]
    return x, gate


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "shape",
    [
        # Retain all five legacy synthetic shapes.
        pytest.param((1, 4096), id="legacy-1x4096"),
        pytest.param((16, 4096), id="legacy-16x4096"),
        pytest.param((32, 3584), id="legacy-32x3584"),
        pytest.param((128, 5120), id="legacy-128x5120"),
        pytest.param((4, 16, 256), id="legacy-3d"),
        # Scalars and the 2048-element block boundary, including masked tails.
        pytest.param((), id="scalar"),
        pytest.param((2048,), id="one-tile"),
        pytest.param((2049,), id="tile-plus-one"),
        pytest.param((7, 33), id="odd-rows-unaligned-width"),
        # Qwen3.5-35B-A3B: 16 attention heads * 256 = 4096 at TP1.
        pytest.param((4096, 4096), id="qwen35-35b-tp1-prefill-synthetic"),
        pytest.param((32, 2048), id="qwen35-35b-tp2-decode-synthetic"),
        # Qwen3.5-27B: 24 attention heads * 256 = 6144 at TP1.
        pytest.param((1, 6144), id="qwen35-27b-tp1-decode-synthetic"),
        pytest.param((4096, 6144), id="qwen35-27b-tp1-prefill-synthetic"),
        pytest.param((32, 3072), id="qwen35-27b-tp2-decode-synthetic"),
    ],
)
def test_fused_sigmoid_mul(shape, dtype):
    from sgl_kernel_npu.operators.activation import fused_sigmoid_mul

    x, gate = generate_test_data(shape, dtype)
    executor = check_accuracy(fused_sigmoid_mul, args=(x, gate), standard=STANDARDS)
    check_performance(
        executor,
        enable_perf=shape in perf_shape and dtype == torch.bfloat16,
    )


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("gate_value", [0.0, -20.0, 20.0])
def test_fused_sigmoid_mul_gate_values(dtype, gate_value):
    from sgl_kernel_npu.operators.activation import fused_sigmoid_mul

    x, gate = generate_test_data((7, 33), dtype)
    gate.fill_(gate_value)
    check_accuracy(fused_sigmoid_mul, args=(x, gate), standard=STANDARDS)


@pytest.mark.parametrize(
    "x_dtype,gate_dtype",
    [
        (x_dtype, gate_dtype)
        for x_dtype in DTYPES
        for gate_dtype in DTYPES
        if x_dtype != gate_dtype
    ],
)
def test_fused_sigmoid_mul_mixed_dtypes(x_dtype, gate_dtype):
    """Preserve the legacy per-input FP32 promotion and x-dtype output."""
    from sgl_kernel_npu.operators.activation import fused_sigmoid_mul

    x, gate = generate_test_data((7, 2049), x_dtype, gate_dtype)
    check_accuracy(fused_sigmoid_mul, args=(x, gate), standard=STANDARDS)


@pytest.mark.parametrize("dtype", DTYPES)
def test_fused_sigmoid_mul_empty(dtype):
    from sgl_kernel_npu.operators.activation import fused_sigmoid_mul

    x, gate = generate_test_data((0, 4096), dtype)
    check_accuracy(fused_sigmoid_mul, args=(x, gate), standard=STANDARDS)
    # No profiling: an empty output launches no device task.


@pytest.mark.parametrize("dtype", DTYPES)
def test_fused_sigmoid_mul_non_contiguous(dtype):
    from sgl_kernel_npu.operators.activation import fused_sigmoid_mul

    x, gate = generate_test_data((33, 7), dtype)
    check_accuracy(fused_sigmoid_mul, args=(x.T, gate.T), standard=STANDARDS)


@_parametrize_round_sigmoid
@pytest.mark.parametrize(
    "shape",
    [
        pytest.param((), id="scalar"),
        pytest.param((2049,), id="tile-plus-one"),
        pytest.param((7, 33), id="odd-rows-unaligned-width"),
        pytest.param(
            (4, 16, 256),
            id="3d",
            marks=pytest.mark.extra_checks,
        ),
        pytest.param((32, 2048), id="multi-row"),
        pytest.param((1, 8192), id="ernie55-hca-gate-decode-t1-w8192"),
        pytest.param((128, 8192), id="ernie55-hca-gate-batch-t128-w8192"),
        pytest.param((1, 16384), id="ernie55-mla-gate-decode-t1-w16384"),
        pytest.param((128, 16384), id="ernie55-mla-gate-batch-t128-w16384"),
    ],
)
@pytest.mark.parametrize(
    "dtype",
    [
        pytest.param(torch.bfloat16, id="bf16"),
        pytest.param(torch.float16, id="fp16"),
        # Rounding an FP32 sigmoid to FP32 is a no-op; supplementary.
        pytest.param(
            torch.float32,
            id="fp32",
            marks=pytest.mark.extra_checks,
        ),
    ],
)
def test_fused_sigmoid_mul_round_sigmoid(shape, dtype, round_sigmoid):
    """Explicit False matches the default; True rounds sigmoid to gate's dtype."""
    from sgl_kernel_npu.operators.activation import fused_sigmoid_mul

    x, gate = generate_test_data(shape, dtype)
    executor = check_accuracy(
        fused_sigmoid_mul,
        args=(x, gate),
        kwargs={"round_sigmoid": round_sigmoid},
        standard=STANDARDS,
    )
    check_performance(
        executor,
        enable_perf=(
            round_sigmoid
            and dtype == torch.bfloat16
            and shape in ERNIE_ROUND_SIGMOID_PERF_SHAPES
        ),
    )


@_parametrize_round_sigmoid
@pytest.mark.parametrize(
    "x_dtype,gate_dtype",
    [
        pytest.param(torch.float32, torch.float16, id="fp32-x-fp16-gate"),
        pytest.param(torch.float32, torch.bfloat16, id="fp32-x-bf16-gate"),
        pytest.param(
            torch.float16,
            torch.float32,
            id="fp16-x-fp32-gate",
            marks=pytest.mark.extra_checks,
        ),
        pytest.param(torch.float16, torch.bfloat16, id="fp16-x-bf16-gate"),
        pytest.param(
            torch.bfloat16,
            torch.float32,
            id="bf16-x-fp32-gate",
            marks=pytest.mark.extra_checks,
        ),
        pytest.param(torch.bfloat16, torch.float16, id="bf16-x-fp16-gate"),
    ],
)
def test_fused_sigmoid_mul_mixed_dtypes_round_sigmoid(
    x_dtype, gate_dtype, round_sigmoid
):
    """With round_sigmoid=True, rounding happens in gate.dtype before the FP32
    multiply; the result is cast to x.dtype."""
    from sgl_kernel_npu.operators.activation import fused_sigmoid_mul

    x, gate = generate_test_data((7, 2049), x_dtype, gate_dtype)
    check_accuracy(
        fused_sigmoid_mul,
        args=(x, gate),
        kwargs={"round_sigmoid": round_sigmoid},
        standard=STANDARDS,
    )


@_parametrize_round_sigmoid
@pytest.mark.parametrize(
    "shape",
    [
        pytest.param((33, 2049), id="single-col-tile-tail"),
        # Width 4097 = _STRIDED_BLOCK_SIZE(4096) + 1 exercises col_tiles > 1
        # and a 1-element masked tail in _fused_sigmoid_mul_2d_kernel.
        pytest.param((17, 4097), id="multi-col-tile-tail"),
    ],
)
@pytest.mark.parametrize(
    "dtype,gate_dtype",
    [
        pytest.param(torch.float16, torch.float16, id="fp16"),
        pytest.param(torch.bfloat16, torch.bfloat16, id="bf16"),
        pytest.param(
            torch.float32,
            torch.float32,
            id="fp32",
            marks=pytest.mark.extra_checks,
        ),
        pytest.param(torch.float32, torch.bfloat16, id="fp32-x-bf16-gate"),
        pytest.param(torch.bfloat16, torch.float32, id="bf16-x-fp32-gate"),
    ],
)
def test_fused_sigmoid_mul_strided_gate_slice(shape, dtype, gate_dtype, round_sigmoid):
    """ERNIE 5.5 Flash gates are strided tail columns of a wider GEMM buffer."""
    from sgl_kernel_npu.operators.activation import fused_sigmoid_mul

    x, gate = generate_strided_gate_data(shape, dtype, gate_dtype)
    assert not gate.is_contiguous()
    check_accuracy(
        fused_sigmoid_mul,
        args=(x, gate),
        kwargs={"round_sigmoid": round_sigmoid},
        standard=STANDARDS,
    )


@_parametrize_round_sigmoid
@pytest.mark.parametrize(
    "dtype",
    [
        pytest.param(torch.bfloat16, id="bf16"),
        pytest.param(torch.float16, id="fp16"),
        pytest.param(
            torch.float32,
            id="fp32",
            marks=pytest.mark.extra_checks,
        ),
    ],
)
def test_fused_sigmoid_mul_strided_x_and_gate(dtype, round_sigmoid):
    """Both inputs may be row slices of wider buffers with odd row strides."""
    from sgl_kernel_npu.operators.activation import fused_sigmoid_mul

    torch.npu.manual_seed(42)
    rows, width = 33, 2049
    x_base = torch.randn((rows, width + 5 + 7), dtype=dtype, device="npu")
    gate_base = torch.randn((rows, width + 3 + 16), dtype=dtype, device="npu")
    x = x_base[:, 5 : 5 + width]
    gate = gate_base[:, 3 : 3 + width]
    assert not x.is_contiguous() and not gate.is_contiguous()
    check_accuracy(
        fused_sigmoid_mul,
        args=(x, gate),
        kwargs={"round_sigmoid": round_sigmoid},
        standard=STANDARDS,
    )


@_parametrize_round_sigmoid
@pytest.mark.parametrize("dtype", DTYPES)
def test_fused_sigmoid_mul_empty_round_sigmoid(dtype, round_sigmoid):
    from sgl_kernel_npu.operators.activation import fused_sigmoid_mul

    x, gate = generate_test_data((0, 4096), dtype)
    check_accuracy(
        fused_sigmoid_mul,
        args=(x, gate),
        kwargs={"round_sigmoid": round_sigmoid},
        standard=STANDARDS,
    )
    # No profiling: an empty output launches no device task.


@_parametrize_round_sigmoid
@pytest.mark.parametrize(
    "dtype",
    [
        pytest.param(torch.bfloat16, id="bf16"),
        pytest.param(torch.float16, id="fp16"),
        pytest.param(
            torch.float32,
            id="fp32",
            marks=pytest.mark.extra_checks,
        ),
    ],
)
@pytest.mark.parametrize(
    "gate_value",
    [
        pytest.param(-1000.0, id="gate-neg-1000"),
        pytest.param(-20.0, id="gate-neg-20", marks=pytest.mark.extra_checks),
        pytest.param(0.0, id="gate-zero"),
        pytest.param(20.0, id="gate-pos-20", marks=pytest.mark.extra_checks),
        pytest.param(1000.0, id="gate-pos-1000"),
    ],
)
def test_fused_sigmoid_mul_round_sigmoid_gate_values(dtype, gate_value, round_sigmoid):
    """Extreme gates saturate sigmoid before optional gate-dtype rounding."""
    from sgl_kernel_npu.operators.activation import fused_sigmoid_mul

    x, gate = generate_test_data((7, 33), dtype)
    gate.fill_(gate_value)
    check_accuracy(
        fused_sigmoid_mul,
        args=(x, gate),
        kwargs={"round_sigmoid": round_sigmoid},
        standard=STANDARDS,
    )


@_parametrize_round_sigmoid
@pytest.mark.parametrize("dtype", DTYPES)
def test_fused_sigmoid_mul_does_not_modify_inputs(dtype, round_sigmoid):
    from sgl_kernel_npu.operators.activation import fused_sigmoid_mul

    if get_skip_acc_check():
        pytest.skip("Accuracy checks are disabled")
    impl, _ = get_test_impls()
    require_test_impl(fused_sigmoid_mul, impl)
    x, gate = generate_test_data((7, 2049), dtype)
    x_orig = x.clone()
    gate_orig = gate.clone()
    out = fused_sigmoid_mul(x, gate, round_sigmoid=round_sigmoid, impl=impl)
    assert out.shape == x.shape
    assert out.dtype == x.dtype
    assert out.device == x.device
    torch.testing.assert_close(x, x_orig, rtol=0, atol=0)
    torch.testing.assert_close(gate, gate_orig, rtol=0, atol=0)


def test_fused_sigmoid_mul_round_sigmoid_semantics():
    """Check the rounded and unrounded formulas against explicit torch ops."""
    from sgl_kernel_npu.operators.activation import fused_sigmoid_mul

    if get_skip_acc_check():
        pytest.skip("Accuracy checks are disabled")
    impl, _ = get_test_impls()
    require_test_impl(fused_sigmoid_mul, impl)
    x, gate = generate_test_data((33, 257), torch.bfloat16)
    sig = torch.sigmoid(gate.float())
    plain_ref = (x.float() * sig).to(x.dtype)
    rounded_ref = (x.float() * sig.to(gate.dtype).float()).to(x.dtype)
    default = fused_sigmoid_mul(x, gate, impl=impl)
    plain = fused_sigmoid_mul(x, gate, round_sigmoid=False, impl=impl)
    rounded = fused_sigmoid_mul(x, gate, round_sigmoid=True, impl=impl)
    assert torch.equal(default, plain)
    assert not torch.equal(plain, rounded)
    assert_accuracy(plain, plain_ref, STANDARDS)
    assert_accuracy(rounded, rounded_ref, STANDARDS)


@pytest.mark.extra_checks
def test_fused_sigmoid_mul_rejects_shape_mismatch():
    """Preserve the legacy same-shape requirement without testing new checks."""
    from sgl_kernel_npu.operators.activation import fused_sigmoid_mul

    impl, _ = get_test_impls()
    x = torch.ones((2, 3), dtype=torch.float32)
    gate = torch.ones((2, 1), dtype=x.dtype)
    with pytest.raises(ValueError, match="same shape"):
        fused_sigmoid_mul(x, gate, impl=impl)


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "value",
    [
        pytest.param(0, id="int-0"),
        pytest.param(1, id="int-1"),
        pytest.param("true", id="str-true"),
        pytest.param(None, id="none"),
    ],
)
def test_fused_sigmoid_mul_rejects_non_bool_round_sigmoid(value):
    from sgl_kernel_npu.operators.activation import fused_sigmoid_mul

    impl, _ = get_test_impls()
    x = torch.ones((2, 3), dtype=torch.float32)
    with pytest.raises(TypeError, match="round_sigmoid must be bool"):
        fused_sigmoid_mul(x, x.clone(), round_sigmoid=value, impl=impl)
