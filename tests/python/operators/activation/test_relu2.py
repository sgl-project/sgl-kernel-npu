"""Public-interface tests for the ReLU-squared activation (``relu(x) ** 2``).

In SGLang, the NPU MoE runner uses this activation for Nemotron-H, whose
default config sets ``mlp_hidden_act="relu2"``. The default config also gives
``moe_intermediate_size=7688``, so grouped gmm1 outputs are ``[tokens, 7688]``
at TP1 and ``[tokens, 3844]`` per rank at TP2. Token counts are synthetic
decode and prefill scenarios rather than traced calls.
"""

import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

STANDARDS = {
    "torch.float32": AccuracyStandard(atol=1e-5, rtol=1e-5),
    "torch.float16": AccuracyStandard(atol=1e-3, rtol=1e-3),
    "torch.bfloat16": AccuracyStandard(atol=1.6e-2, rtol=1.6e-2),
}
DTYPES = [torch.float32, torch.float16, torch.bfloat16]
perf_shape = [
    (1, 7688),
    (32, 3844),
    (4096, 7688),
]


def generate_test_data(shape, dtype, mode="normal"):
    torch.npu.manual_seed(42)
    x = torch.randn(shape, dtype=dtype)
    if mode == "zero":
        x.zero_()
    elif mode == "negative":
        x.abs_().neg_()
    elif mode != "normal":
        raise ValueError(f"Unknown mode: {mode}")
    return (x,)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("mode", ["normal", "zero", "negative"])
@pytest.mark.parametrize(
    "shape",
    [
        pytest.param((1, 7688), id="nemotron-h-tp1-decode"),
        pytest.param((32, 7688), id="nemotron-h-tp1-decode-batched"),
        pytest.param((32, 3844), id="nemotron-h-tp2-decode-batched"),
        pytest.param((4096, 7688), id="nemotron-h-tp1-prefill"),
        pytest.param((4, 16, 256), id="n-dimensional"),
        pytest.param((), id="scalar"),
        pytest.param((2048,), id="one-tile"),
        pytest.param((2049,), id="tile-plus-one"),
        pytest.param((7, 33), id="odd-rows-unaligned-width"),
    ],
)
def test_relu2(shape, dtype, mode):
    from sgl_kernel_npu.operators.activation import relu2

    (x,) = generate_test_data(shape, dtype, mode)
    executor = check_accuracy(relu2, args=(x,), standard=STANDARDS)
    check_performance(
        executor,
        enable_perf=(
            shape in perf_shape and dtype == torch.bfloat16 and mode == "normal"
        ),
    )


@pytest.mark.parametrize("dtype", DTYPES)
def test_relu2_empty(dtype):
    from sgl_kernel_npu.operators.activation import relu2

    (x,) = generate_test_data((0, 7688), dtype)
    check_accuracy(relu2, args=(x,), standard=STANDARDS)
    # No profiling: an empty output launches no device task.


@pytest.mark.parametrize("dtype", DTYPES)
def test_relu2_non_contiguous(dtype):
    from sgl_kernel_npu.operators.activation import relu2

    (x,) = generate_test_data((33, 7), dtype)
    check_accuracy(relu2, args=(x.T,), standard=STANDARDS)
