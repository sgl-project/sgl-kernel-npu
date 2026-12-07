import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import assert_accuracy, check_accuracy
from tests.python.utils.common import (
    get_skip_acc_check,
    get_test_impls,
    make_executor,
    require_distinct_impls,
    require_test_impl,
)
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

perf_shape = [(4096, 3072), (128, 1536)]
quant_standard = {
    "torch.int8": AccuracyStandard(1, 0),
    "torch.float32": AccuracyStandard(0, 5e-3),
}


def generate_data(shape, full):
    torch.manual_seed(42)
    counts = [0, 32, 0, 0, 10, 0, 0, 0, 100, 0, 0, 5, 5, 5, 0, 0]
    if full:
        counts = [shape[0]] + [0] * 15
    return torch.randn(shape, dtype=torch.bfloat16), torch.tensor(
        counts, dtype=torch.int64
    )


def _check_swiglu_int8_accuracy(operator, x, counts, do_limit):
    args = (x, counts, 1)
    executor = make_executor(operator, args=args, kwargs={"do_limit": do_limit})
    if get_skip_acc_check():
        require_test_impl(operator, executor.impl)
        return executor

    require_distinct_impls(operator, executor.impl, executor.impl_ref)
    actual, scale = executor()
    expected, scale_ref = operator(*args, do_limit=do_limit, impl=executor.impl_ref)
    rows = int(counts.sum())
    actual, expected = actual[:rows], expected[:rows]
    assert_accuracy(
        (actual, scale[:rows]), (expected, scale_ref[:rows]), standard=quant_standard
    )
    mean_error = (actual.float() - expected.float()).abs().mean()
    assert mean_error < 2e-2, f"Mean absolute INT8 error: {mean_error.item()}"
    executor.accuracy_checked = True
    return executor


@pytest.mark.parametrize(
    "shape,need_quant",
    [
        pytest.param((1, 1536), False, id="qwen3-30b-a3b-moe-decode"),
        pytest.param((128, 1536), True, id="qwen3-30b-a3b-moe-int8-prefill"),
    ],
)
def test_swiglu_quant(shape, need_quant):
    from sgl_kernel_npu.operators.activation import swiglu_quant

    x, counts = generate_data(shape, full=True)
    if need_quant:
        executor = _check_swiglu_int8_accuracy(swiglu_quant, x, counts, do_limit=False)
    else:
        args = (x, counts, 1)
        kwargs = {"need_quant": False, "do_limit": False}
        executor = make_executor(swiglu_quant, args=args, kwargs=kwargs)
        if not get_skip_acc_check():
            require_distinct_impls(swiglu_quant, executor.impl, executor.impl_ref)
            actual, _ = executor()
            expected, _ = swiglu_quant(*args, **kwargs, impl=executor.impl_ref)
            assert_accuracy(actual, expected)
            executor.accuracy_checked = True
    check_performance(executor, enable_perf=shape in perf_shape)


@pytest.mark.parametrize("do_limit", [False, True])
def test_swiglu_quant_partial_buffer(do_limit):
    from sgl_kernel_npu.operators.activation import swiglu_quant

    x, counts = generate_data((4096, 3072), full=False)
    executor = _check_swiglu_int8_accuracy(swiglu_quant, x, counts, do_limit)
    check_performance(executor, enable_perf=x.shape in perf_shape)


@pytest.mark.extra_checks
@pytest.mark.parametrize("positional", [False, True], ids=["keyword", "positional"])
def test_clamp_before_silu_rejects_oversized_input(positional):
    pytest.importorskip("triton.language.extra.cann.extension")
    from sgl_kernel_npu.operators.activation import swiglu_quant

    impl, _ = get_test_impls()
    if impl not in ("auto", "triton"):
        pytest.skip("The width limit applies to the Triton implementation")
    x, counts = generate_data((1, 16386), full=True)
    with pytest.raises(ValueError, match=r"up to 16384 total columns .* got 16386"):
        if positional:
            swiglu_quant(x, counts, 1, True, False, 7.0, True, impl=impl)
        else:
            swiglu_quant(x, counts, 1, clamp_before_silu=True, impl=impl)


def replay_groups(rows, group_list_type):
    counts = torch.tensor([rows // 2, 0, rows - rows // 2] + [0] * 14)
    return counts.cumsum(0) if group_list_type == 0 else counts


def generate_replay_data(capacity, group_list_type, rows=48):
    torch.manual_seed(23)
    x = torch.full((capacity, 4608), float("nan"), device="npu", dtype=torch.bfloat16)
    x[:rows].copy_((torch.randn(rows, 4608) * 6).to(x))
    x[0].zero_()
    return x, replay_groups(rows, group_list_type).to(x.device)


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "group_list_type,capacity,rows",
    [
        pytest.param(1, 3072, 48, id="arch35-decode-counts-48-active"),
        pytest.param(0, 12288, 4096, id="arch35-prefill-cumsum-4096-active"),
    ],
)
def test_arch35_clipped_swiglu_quant_perf(group_list_type, capacity, rows):
    pytest.importorskip("torch_npu")
    from sgl_kernel_npu.operators.activation import swiglu_quant
    from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware

    if get_hardware().generation != Generation.ARCH35:
        pytest.skip("arch35 standalone operator benchmark")

    x, groups = generate_replay_data(capacity, group_list_type, rows)
    executor = check_accuracy(
        swiglu_quant,
        args=(x, groups, group_list_type),
        kwargs={"limit": 10.0, "clamp_before_silu": True},
        standard=quant_standard,
        result_transform=lambda outputs: tuple(t[:rows] for t in outputs),
    )
    check_performance(executor, enable_perf=True)


@pytest.mark.parametrize(
    "group_list_type,capacity",
    [
        pytest.param(1, 3072, id="type-1-counts-decode-capacity"),
        pytest.param(0, 12288, id="type-0-inclusive-cumsum-fixed-capacity-prefill"),
    ],
)
def test_clamp_before_silu_valid_rows_replay(group_list_type, capacity):
    pytest.importorskip("torch_npu")
    from sgl_kernel_npu.operators.activation import swiglu_quant
    from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware

    if get_hardware().generation != Generation.ARCH22:
        pytest.skip("A3 model shape coverage")

    impl, _ = get_test_impls()
    if impl not in ("auto", "triton"):
        pytest.skip("Replay requires a graph-capturable implementation")
    x, group_list = generate_replay_data(capacity, group_list_type)
    args = (x, group_list, group_list_type)
    kwargs = {"limit": 10.0, "clamp_before_silu": True}
    executor = check_accuracy(
        swiglu_quant,
        args=args,
        kwargs=kwargs,
        standard=quant_standard,
        result_transform=lambda outputs: tuple(t[:48] for t in outputs),
    )
    if executor.accuracy_checked:
        check_clipped_replay(executor)
    check_performance(executor, enable_perf=x.shape in perf_shape)


def check_clipped_replay(executor):
    x, group_list, group_list_type = executor.args
    executor()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        quant, scale = executor()

    def check_rows(rows):
        qref, sref = executor(impl=executor.impl_ref)
        torch.testing.assert_close(scale[:rows], sref[:rows], rtol=2e-5, atol=0)
        error = (quant[:rows].to(torch.int16) - qref[:rows]).abs()
        assert error.max().item() <= 1
        assert error.float().mean().item() < 0.01
        assert scale[0].item() == torch.tensor(1e-30).item()
        assert not quant[0].any().item()

    graph.replay()
    torch.npu.synchronize()
    check_rows(48)
    previous_quant = quant[:48].clone()
    previous_scale = scale[:48].clone()

    group_list.copy_(replay_groups(0, group_list_type))
    graph.replay()
    torch.npu.synchronize()
    torch.testing.assert_close(quant[:48], previous_quant, atol=0, rtol=0)
    torch.testing.assert_close(scale[:48], previous_scale, atol=0, rtol=0)

    group_list.copy_(replay_groups(7, group_list_type))
    x[1:7].mul_(-0.5)
    x[7:48].fill_(float("nan"))
    graph.replay()
    torch.npu.synchronize()
    check_rows(7)
    torch.testing.assert_close(quant[7:48], previous_quant[7:], atol=0, rtol=0)
    torch.testing.assert_close(scale[7:48], previous_scale[7:], atol=0, rtol=0)


def generate_rounding_data():
    # Repeated gates and signed half-sized up values exercise both INT8 ties.
    gates = (torch.arange(-80, 81, dtype=torch.float32) / 8).reshape(-1, 1)
    up = torch.tensor([1.0, 0.5, -0.5, -1.0]).repeat(32)
    x = torch.cat((gates.expand(-1, up.numel()), up.expand(len(gates), -1)), dim=1)
    x = x.to(dtype=torch.bfloat16, device="npu")
    counts = torch.tensor([len(gates)] + [0] * 31, device="npu", dtype=torch.int64)
    return x, counts


def test_clamp_before_silu_half_integer_rounding():
    pytest.importorskip("torch_npu")
    from sgl_kernel_npu.operators.activation import swiglu_quant
    from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware

    if get_hardware().generation not in (Generation.ARCH22, Generation.ARCH35):
        pytest.skip("Clipped SwiGLU rounding requires A3 or A5")

    x, counts = generate_rounding_data()
    executor = check_accuracy(
        swiglu_quant,
        args=(x, counts, 1),
        kwargs={"limit": 10.0, "clamp_before_silu": True},
        standard=quant_standard,
    )
    if executor.accuracy_checked:
        q, scale = executor()
        gate, up = x.float().chunk(2, dim=-1)
        values = torch.nn.functional.silu(gate) * up
        scale_ref = (values.abs().amax(dim=-1) / 127.0).clamp_min(1e-30)
        q_ref = (values / scale_ref[:, None] + 0.5).floor().to(torch.int8)
        torch.testing.assert_close(q.cpu(), q_ref.cpu(), rtol=0, atol=0)
        torch.testing.assert_close(scale.cpu(), scale_ref.cpu(), rtol=0, atol=0)
    check_performance(executor, enable_perf=x.shape in perf_shape)
