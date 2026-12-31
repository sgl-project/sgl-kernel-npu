"""Fused GMM accuracy, graph replay and selected performance via the public API."""

import pytest

torch = pytest.importorskip("torch")
torch_npu = pytest.importorskip("torch_npu")

import sgl_kernel_npu  # noqa: F401
from sgl_kernel_npu.operators.moe import grouped_matmul_swiglu_quant

from tests.python.utils.common import (
    get_skip_acc_check,
    get_test_impls,
    make_executor,
    require_distinct_impls,
    require_test_impl,
)
from tests.python.utils.performance import check_performance

_GRAPH_IMPLS = {"auto", "ascendc"}
_SMALL_SHAPE = (4, 32, 512, 1024)
perf_shape = [(24, 16, 5120, 4608)]


@pytest.fixture
def internal_format():
    impl, impl_ref = get_test_impls()
    require_test_impl(grouped_matmul_swiglu_quant, impl)
    selected_impls = {impl} if get_skip_acc_check() else {impl, impl_ref}
    if selected_impls & _GRAPH_IMPLS and not hasattr(
        torch.ops.npu, "grouped_matmul_swiglu_quant"
    ):
        pytest.skip("GroupedMatmulSwigluQuant wheel required")
    previous = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT")
    torch.npu.config.allow_internal_format = True
    yield
    torch_npu._C._npu_setOption({"ALLOW_INTERNAL_FORMAT": previous.decode()})


def _inputs(shape, counts, limit, scale_groups):
    experts, rows, k, n = shape
    torch.manual_seed(31 if scale_groups else 17)
    x = torch.randint(-96, 96, (rows, k), dtype=torch.int8, device="npu")
    kwargs = {}
    if scale_groups:
        unpacked = torch.randint(-8, 8, (experts, k, n), dtype=torch.int8, device="npu")
        packed = (unpacked[..., ::2] & 15) | (unpacked[..., 1::2] << 4)
        weight = torch_npu.npu_format_cast(packed.contiguous(), 29)
        weight = weight.view(torch.int32).contiguous()
        assert torch.ops.npu.get_npu_format(weight) == 29
        scales = torch.randint(1, 4, (experts, scale_groups, n), device="npu").float()
        scales *= 1 / 256
        compensation = (
            unpacked.float().reshape(experts, scale_groups, -1, n).sum(dim=2) * scales
        ).sum(dim=1) * 8
        scale = scales.view(torch.int32).to(torch.int64)
        if scale_groups == 1:
            scale = scale.squeeze(1)
        kwargs["weight_assist_matrix"] = compensation
    else:
        weight = torch.randint(
            -100, 100, (experts, k, n), device="npu", dtype=torch.int8
        )
        weight = torch_npu.npu_format_cast(weight, 29)
        scale = torch.full((experts, n), 0.01, device="npu", dtype=torch.bfloat16)
    x_scale = torch.full((rows,), 1 / 32 if scale_groups else 0.01, device="npu")
    ends = torch.tensor(counts, device="npu", dtype=torch.int64).cumsum(0)
    return (x, weight, scale, x_scale, ends, limit), kwargs


def _check_valid_rows(actual, expected, shape, valid, rtol):
    rows, n = shape[1], shape[3]
    quant, scale = actual
    assert quant.shape == (rows, n // 2) and quant.dtype == torch.int8
    assert scale.shape == (rows,) and scale.dtype == torch.float32
    if valid:
        a, b = [q[:valid].float() * s[:valid, None] for q, s in (actual, expected)]
        relative_rms = (
            (a - b).square().mean() / b.square().mean().clamp_min(1e-30)
        ).sqrt()
        assert relative_rms.item() < rtol


@pytest.mark.parametrize(
    "shape,counts,limit,scale_groups",
    [
        pytest.param(
            _SMALL_SHAPE, (0, 1, 5, 0), 10.0, 0, id="w8a8-clipped-uneven-experts"
        ),
        pytest.param(
            _SMALL_SHAPE, (0, 0, 0, 0), 0.0, 0, id="w8a8-unclipped-capture-empty"
        ),
        pytest.param(_SMALL_SHAPE, (0, 3, 5, 0), 0.25, 1, id="w4a8-per-channel"),
        pytest.param(_SMALL_SHAPE, (0, 3, 5, 0), 0.25, 2, id="w4a8-per-group"),
        pytest.param(
            perf_shape[0],
            (0, 2, 6, 0) + (0,) * 20,
            10.0,
            0,
            id="deepseek-v4-flash-w8a8-decode-e24-k5120-n4608",
        ),
    ],
)
def test_grouped_matmul_swiglu_quant(
    shape, counts, limit, scale_groups, internal_format
):
    args, kwargs = _inputs(shape, counts, limit, scale_groups)
    executor = make_executor(grouped_matmul_swiglu_quant, args, kwargs=kwargs)
    skip_accuracy = get_skip_acc_check()
    if not skip_accuracy:
        require_distinct_impls(
            grouped_matmul_swiglu_quant, executor.impl, executor.impl_ref
        )
        reference = make_executor(
            grouped_matmul_swiglu_quant, args, kwargs=kwargs, impl=executor.impl_ref
        )
        tolerance = 0.02 if scale_groups else 0.01
        _check_valid_rows(executor(), reference(), shape, sum(counts), tolerance)
        executor.accuracy_checked = True

    check_performance(executor, enable_perf=shape in perf_shape)

    if skip_accuracy or executor.impl not in _GRAPH_IMPLS or shape != _SMALL_SHAPE:
        return

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        actual = executor()
    x, _, _, _, ends, _ = args
    for changed_counts in ((8,) * 4, (0,) * 4, (0, 1, 5, 0)):
        x.random_(-96, 96)
        ends.copy_(torch.tensor(changed_counts, device="npu").cumsum(0))
        graph.replay()
        _check_valid_rows(actual, reference(), shape, sum(changed_counts), tolerance)


@pytest.mark.parametrize(
    "n,scale_groups,alignment",
    [
        pytest.param(1040, 0, 32, id="w8a8-n-not-multiple-of-32"),
        pytest.param(1056, 1, 64, id="w4a8-n-not-multiple-of-64"),
    ],
)
def test_native_rejects_unaligned_n(n, scale_groups, alignment, internal_format):
    impl, _ = get_test_impls()
    if get_skip_acc_check() or impl not in _GRAPH_IMPLS:
        pytest.skip("Requires native CANN validation")
    args, kwargs = _inputs((1, 2, 64, n), (2,), 10.0, scale_groups)
    with pytest.raises(RuntimeError, match=f"N must be a multiple of {alignment}"):
        grouped_matmul_swiglu_quant(*args, **kwargs, impl=impl)


@pytest.mark.parametrize(
    "hidden,width,counts,limit",
    [
        pytest.param(
            576,
            512,
            (7, 0, 0, 8, 7169, 7160, 7177, 0),
            0.0,
            id="prenz-key6-4-splits-unclipped",
        ),
        pytest.param(
            576,
            512,
            (7, 0, 0, 8, 7169, 7160, 7177, 0),
            7.0,
            id="prenz-key6-4-splits-clipped",
        ),
        pytest.param(
            576,
            64,
            (7, 0, 0, 8, 30825, 9, 0, 0),
            0.0,
            id="prenz-key6-2-splits-tight-ub",
        ),
        pytest.param(
            544,
            256,
            (7, 0, 0, 8, 1, 1, 0, 0),
            0.0,
            id="nd-fallback-key2-unaligned-k544",
        ),
    ],
)
def test_w4a8_msd_prenz_and_fallback(hidden, width, counts, limit, internal_format):
    impl, _ = get_test_impls()
    if get_skip_acc_check() or impl not in _GRAPH_IMPLS:
        pytest.skip("Requires native CANN validation")
    with torch.device("cpu"):
        groups = torch.tensor(counts, dtype=torch.int64)
        tokens = int(groups.sum())
        expert_ids = torch.arange(len(counts)).repeat_interleave(groups)
        group_list = groups.cumsum(0)

        rows = torch.arange(tokens)
        x = ((rows[:, None] + torch.arange(hidden)) % 5 - 2).to(torch.int8)
        tail_start = hidden - width
        x[rows, tail_start + (rows * 73 + 11) % width] = (rows % 5 + 3).to(torch.int8)
        x_scale = torch.tensor([0.5, 1.0, 2.0])[rows % 3]

        columns = (
            tail_start
            + (torch.arange(width) + 13 * torch.arange(len(counts))[:, None]) % width
        )
        factor = torch.arange(1, len(counts) + 1, dtype=torch.int8) % 7 + 1
        matrix = (
            torch.eye(hidden, dtype=torch.int8)[columns].repeat(1, 2, 1).transpose(1, 2)
            * factor[:, None, None]
        )
        packed = (matrix[..., ::2] & 15) | (matrix[..., 1::2] << 4)
        weight_scale = torch.ones(len(counts), 2 * width).view(torch.int32).long()
        assist = (8 * factor.float())[:, None].repeat(1, 2 * width)
    weight = (
        torch_npu.npu_format_cast(packed.contiguous().npu(), 29)
        .view(torch.int32)
        .contiguous()
    )

    codes, scales = grouped_matmul_swiglu_quant(
        x.npu(),
        weight,
        weight_scale.npu(),
        x_scale.npu(),
        group_list.npu(),
        limit,
        weight_assist_matrix=assist.npu(),
        impl=impl,
    )

    projected = (
        x.gather(1, columns[expert_ids]).float()
        * factor[expert_ids, None]
        * x_scale[:, None]
    )
    gate = projected
    up = projected
    if limit > 0.0:
        gate = gate.clamp(max=limit)
        up = up.clamp(min=-limit, max=limit)
    expected = torch.nn.functional.silu(gate) * up
    expected_scales = expected.abs().amax(dim=1) / 127.0
    expected_codes = (expected / expected_scales[:, None]).round().to(torch.int8)
    torch.testing.assert_close(scales.cpu(), expected_scales, rtol=1e-3, atol=1e-6)
    torch.testing.assert_close(codes.cpu(), expected_codes, rtol=0, atol=0)
