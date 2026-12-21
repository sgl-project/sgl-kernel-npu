"""Inference and ACLNN contracts shared by the hyper-connection operators."""

import pytest
import torch
import torch_npu
from sgl_kernel_npu.operators.hyper_conn import hc_combine, hc_mix
from sgl_kernel_npu.operators.norm import (
    can_use_grouped_gemma_rmsnorm,
    grouped_gemma_rmsnorm,
)

from tests.python.operators.hyper_conn.test_hc_mix import _cast_fractal_nz
from tests.python.utils.common import get_skip_acc_check, require_test_impl


def _rand(*shape):
    return torch.randn(shape, dtype=torch.bfloat16, device="npu") * 0.02


@pytest.mark.parametrize(
    "impl",
    [
        "auto",
        pytest.param("triton", marks=pytest.mark.extra_checks),
        pytest.param("ascendc", marks=pytest.mark.extra_checks),
        pytest.param("torch_native", marks=pytest.mark.extra_checks),
    ],
)
@pytest.mark.parametrize("op", [grouped_gemma_rmsnorm, hc_mix, hc_combine])
def test_parameter_inference(op, impl):
    require_test_impl(op, impl)
    x = _rand(16, 10240)
    if op is grouped_gemma_rmsnorm:
        inputs, weights, tail = (x,), (_rand(10240),), (2560, 1e-6)
        assert can_use_grouped_gemma_rmsnorm(x, weights[0], 2560)
        assert not can_use_grouped_gemma_rmsnorm(x, weights[0], 1280)
    elif op is hc_mix:
        inputs, weights, tail = (x,), (_rand(320, 10240), _rand(10240, 320)), (4, 2560)
    else:
        inputs, weights, tail = (
            (_rand(16, 2560), x, _rand(16, 10240)),
            (_rand(4, 10240),),
            (4, 2560),
        )
    params = tuple(torch.nn.Parameter(w) for w in weights)
    args = (*inputs, *params, *tail)
    detached = (*inputs, *(p.detach() for p in params), *tail)
    check = not get_skip_acc_check()
    if check:
        saved = [t.clone() for t in (*inputs, *weights)]
        expected = op(*detached, impl=impl)
    with torch.enable_grad(), pytest.raises(ValueError, match="inference only"):
        op(*args, impl=impl)
    out = torch.empty_like(x, requires_grad=True)
    for context in (torch.no_grad, torch.inference_mode):
        with context():
            actual = op(*args, impl=impl)
            assert actual.dtype == x.dtype
            assert actual.shape == ((16, 2560) if op is hc_mix else x.shape)
            assert all(p.requires_grad for p in params)
            if check:
                assert torch.equal(actual, expected)
                for t, original in zip((*inputs, *weights), saved):
                    assert torch.equal(t, original)
            if op is not hc_mix:
                with pytest.raises(ValueError, match="inference only"):
                    op(*detached, out=out, impl=impl)


@pytest.mark.extra_checks
@pytest.mark.parametrize("norm", [True, False])
def test_adapter_schema(norm):
    require_test_impl(grouped_gemma_rmsnorm if norm else hc_combine, "ascendc")
    x = _rand(16, 256)
    if norm:
        op = torch.ops.npu.hyper_conn_grouped_norm
        args = (x, _rand(256), 64, 1e-6)
    else:
        op = torch.ops.npu.hyper_conn_branch_combine
        args = (_rand(16, 64), x, _rand(16, 4), 4)
    out = torch.full_like(x, float("nan"))
    for t in (x, out):
        assert torch_npu.get_npu_format(t) in (2, "ND")
    torch.library.opcheck(op.default, args, test_utils=("test_schema",))
    torch.library.opcheck(
        op.out, args, {"out": torch.zeros_like(x)}, test_utils=("test_schema",)
    )
    result = op.default(*args)
    assert not torch._C._is_alias_of(result, x)
    returned = op.out(*args, out=out)
    assert returned.data_ptr() == out.data_ptr()
    assert torch._C._is_alias_of(returned, out)
    if not get_skip_acc_check():
        assert torch.equal(out, result)


@pytest.mark.extra_checks
def test_adapter_rejects_internal_format():
    require_test_impl(hc_mix, "ascendc")
    x = _rand(16, 256)
    nz = _cast_fractal_nz(x)
    assert nz.is_contiguous()
    ops = torch.ops.npu
    for op, args, kwargs in [
        (ops.hyper_conn_scaled_silu, (nz, 4.0), {}),
        (ops.hyper_conn_branch_mix, (nz, x, 4), {}),
        (ops.hyper_conn_grouped_norm, (nz, _rand(256), 64, 1e-6), {}),
        (ops.hyper_conn_grouped_norm.out, (x, _rand(256), 64, 1e-6), {"out": nz}),
        (ops.hyper_conn_branch_combine, (_rand(16, 64), nz, _rand(16, 4), 4), {}),
        (
            ops.hyper_conn_branch_combine.out,
            (_rand(16, 64), x, _rand(16, 4), 4),
            {"out": nz},
        ),
    ]:
        with pytest.raises(RuntimeError, match="ND physical format"):
            op(*args, **kwargs)
