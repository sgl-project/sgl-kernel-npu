# SPDX-License-Identifier: Apache-2.0

import pytest

torch = pytest.importorskip("torch")
from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.common import (
    get_skip_acc_check,
    get_test_impls,
    require_test_impl,
)
from tests.python.utils.performance import check_performance
from tests.python.utils.vision import (
    FULL_ROWS,
    HIDDEN_SIZE,
    LOCAL_ROWS,
    SMALL_ROWS,
    generate_data,
)

perf_shape = [(SMALL_ROWS, HIDDEN_SIZE), (FULL_ROWS, HIDDEN_SIZE)]


@pytest.mark.parametrize(
    "shape",
    [
        pytest.param((1, 64), id="edge-1x64"),
        pytest.param((513, 512), marks=pytest.mark.extra_checks, id="tail-513x512"),
        pytest.param((SMALL_ROWS, HIDDEN_SIZE), id="image-574x424"),
        pytest.param(
            (LOCAL_ROWS, HIDDEN_SIZE),
            marks=pytest.mark.extra_checks,
            id="tp4-local-2148",
        ),
        pytest.param((FULL_ROWS, HIDDEN_SIZE), id="image-2400x1700"),
    ],
)
def test_add_rmsnorm(shape):
    from sgl_kernel_npu.operators.multimodal import add_rmsnorm

    x = generate_data(*shape)
    branch = torch.randn_like(x)
    weight = torch.randn(shape[1], dtype=torch.float32)
    out = (torch.empty_like(x), torch.empty_like(x))
    executor = check_accuracy(
        add_rmsnorm,
        args=(x, branch, weight, 1e-6),
        kwargs={"out": out},
        mutable_kwargs=("out",),
    )
    # Only the normalized output can differ due to FP32 reduction order.
    if executor.accuracy_checked:
        torch.testing.assert_close(out[0], x + branch, atol=0, rtol=0)
    check_performance(executor, enable_perf=shape in perf_shape)


@pytest.mark.extra_checks
def test_add_rmsnorm_reuses_residual():
    from sgl_kernel_npu.operators.multimodal import add_rmsnorm

    if get_skip_acc_check():
        pytest.skip("accuracy checks disabled")
    impl, _ = get_test_impls()
    require_test_impl(add_rmsnorm, impl)
    # A wide dynamic range exposes changes in the FP32 reduction order.
    x = generate_data(SMALL_ROWS + 1, HIDDEN_SIZE)[1:]
    x *= (torch.randn_like(x, dtype=torch.float32) * 2.3).exp()
    branch = torch.randn_like(x) * 0.03
    weight = torch.randn(HIDDEN_SIZE, dtype=torch.float32)
    expected = x.clone()
    # Distinct Tensor objects over exactly the same contiguous range.
    out = (x[:], torch.empty_like(x))
    for _ in range(2):
        expected = expected + branch
        fp = expected.float()
        inv = torch.rsqrt(fp.square().mean(-1, keepdim=True) + 1e-5)
        add_rmsnorm(x, branch, weight, 1e-5, out=out, impl=impl)
        torch.testing.assert_close(out[0], expected, atol=0, rtol=0)
        torch.testing.assert_close(
            out[1],
            (fp * inv * weight).bfloat16(),
            atol=0,
            rtol=torch.finfo(torch.bfloat16).eps,
        )


@pytest.mark.extra_checks
def test_rejects_invalid_inputs():
    from sgl_kernel_npu.operators.multimodal import add_rmsnorm

    impl, _ = get_test_impls()
    x = generate_data(7, 64)
    with pytest.raises(ValueError, match="overlap"):
        add_rmsnorm(x, torch.randn_like(x), x[0].float(), 1e-6, out=(x, x), impl=impl)

    rows = generate_data(8, 64)
    with pytest.raises(ValueError, match="overlap"):
        add_rmsnorm(
            rows[:-1],
            x,
            x[0].float(),
            1e-6,
            out=(rows[1:], torch.empty_like(x)),
            impl=impl,
        )
    for eps in (torch.finfo(torch.float32).tiny / 2, float("nan")):
        with pytest.raises(ValueError, match="eps"):
            add_rmsnorm(
                x, x, x[0].float(), eps, out=(rows[:7], torch.empty_like(x)), impl=impl
            )
