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
from tests.python.utils.common import (
    get_skip_acc_check,
    get_test_impls,
    require_test_impl,
)
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

STANDARDS = {
    "torch.float32": AccuracyStandard(atol=1e-5, rtol=1e-5),
    "torch.float16": AccuracyStandard(atol=1e-3, rtol=1e-3),
    "torch.bfloat16": AccuracyStandard(atol=1.6e-2, rtol=1.6e-2),
}
DTYPES = [torch.float32, torch.float16, torch.bfloat16]
PERF_SHAPES = [
    (1, 7688),
    (32, 3844),
    (4096, 7688),
]


def generate_test_data(shape, dtype, mode="normal"):
    torch.npu.manual_seed(42)
    x = torch.randn(shape, dtype=dtype, device="npu")
    if mode == "zero":
        x.zero_()
    elif mode == "negative":
        x.abs_().neg_()
    elif mode != "normal":
        raise ValueError(f"Unknown mode: {mode}")
    return (x,)


@pytest.mark.parametrize(
    "shape,dtype,mode",
    [
        pytest.param(
            shape,
            dtype,
            mode,
            id=f"{shape_id}-{str(dtype).removeprefix('torch.')}-{mode}",
            marks=(
                ()
                if (
                    mode == "normal"
                    and dtype == torch.bfloat16
                    and shape in PERF_SHAPES + [(2049,)]
                )
                else pytest.mark.extra_checks
            ),
        )
        for shape, shape_id in [
            ((1, 7688), "nemotron-h-tp1-decode"),
            ((32, 7688), "nemotron-h-tp1-batch32"),
            ((32, 3844), "nemotron-h-tp2-decode"),
            ((4096, 7688), "nemotron-h-tp1-prefill"),
            ((4, 16, 256), "edge-3d"),
            ((), "scalar"),
            ((2048,), "one-tile"),
            ((2049,), "tile-plus-one"),
            ((7, 33), "edge-odd"),
        ]
        for dtype in DTYPES
        for mode in ("normal", "zero", "negative")
    ],
)
def test_relu2(shape, dtype, mode):
    from sgl_kernel_npu.operators.activation import relu2

    (x,) = generate_test_data(shape, dtype, mode)
    executor = check_accuracy(relu2, args=(x,), standard=STANDARDS)
    check_performance(
        executor,
        enable_perf=(
            shape in PERF_SHAPES and dtype == torch.bfloat16 and mode == "normal"
        ),
    )


@pytest.mark.extra_checks
@pytest.mark.parametrize("dtype", DTYPES)
def test_relu2_empty(dtype):
    from sgl_kernel_npu.operators.activation import relu2

    (x,) = generate_test_data((0, 7688), dtype)
    check_accuracy(relu2, args=(x,), standard=STANDARDS)
    if not get_skip_acc_check():
        impl, _ = get_test_impls()
        require_test_impl(relu2, impl)
        non_contig = torch.empty((7688, 0), dtype=dtype, device="npu").T
        out = relu2(non_contig, impl=impl)
        assert out.shape == non_contig.shape
        assert out.is_contiguous()
    # No profiling: an empty output launches no device task.


@pytest.mark.extra_checks
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("layout", ["transpose", "slice", "expand"])
def test_relu2_non_contiguous(dtype, layout):
    from sgl_kernel_npu.operators.activation import relu2

    if get_skip_acc_check():
        pytest.skip("accuracy checks disabled")
    (x,) = generate_test_data((33, 7), dtype)
    if layout == "transpose":
        view = x.T
    elif layout == "slice":
        view = x[1::2, ::2]
    else:
        view = x[:1].expand(33, -1)
    impl, _ = get_test_impls()
    require_test_impl(relu2, impl)
    before = x.clone()
    expected = torch.relu(view.float()).square().to(dtype)
    actual = relu2(view, impl=impl)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(x, before, atol=0, rtol=0)


@pytest.mark.extra_checks
@pytest.mark.parametrize("dtype", DTYPES)
def test_relu2_special_values(dtype):
    from sgl_kernel_npu.operators.activation import relu2

    if get_skip_acc_check():
        pytest.skip("accuracy checks disabled")
    impl, _ = get_test_impls()
    require_test_impl(relu2, impl)
    x = torch.tensor(
        [float("-inf"), -0.0, 0.0, 0.3, 256.0, float("inf"), float("nan")],
        dtype=dtype,
        device="npu",
    )
    torch.testing.assert_close(
        relu2(x, impl=impl),
        torch.relu(x.float()).square().to(dtype),
        atol=0,
        rtol=0,
        equal_nan=True,
    )
