import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import assert_accuracy
from tests.python.utils.common import (
    get_skip_acc_check,
    get_test_impls,
    make_executor,
    require_distinct_impls,
)
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

perf_shape = [(32, 2048, 4, 1), (4, 4096, 4, 4)]


def generate_data(shape, dtype, has_bias, speculative):
    batch, dim, width, steps = shape
    torch.manual_seed(42)
    state_len = width - 1 + steps - 1
    x = torch.randn(batch, steps, dim, dtype=dtype).transpose(1, 2)
    if not speculative:
        x = x.squeeze(-1)
    state = torch.randn(batch + 1, state_len, dim, dtype=dtype).transpose(1, 2)
    weight = torch.randn(dim, width, dtype=dtype)
    bias = torch.randn(dim, dtype=dtype) if has_bias else None
    indices = torch.arange(batch, dtype=torch.int32).flip(0)
    accepted = torch.ones(batch, dtype=torch.int32) if speculative else None
    intermediate = (
        torch.full((batch + 1, steps, dim, width - 1), -99, dtype=dtype)
        if speculative
        else None
    )
    return dict(
        x=x,
        conv_state=state,
        weight=weight,
        bias=bias,
        activation="swish",
        conv_state_indices=indices,
        num_accepted_tokens=accepted,
        intermediate_conv_window=intermediate,
    )


def _assert_original_standard(actual, expected):
    delta = (actual.float() - expected.float()).abs()
    if delta.max() <= 1e-6:
        return
    ratio = delta.square().mean().sqrt() / (
        expected.float().square().mean().sqrt() + 1e-8
    )
    assert_accuracy(
        ratio,
        torch.zeros_like(ratio),
        standard={"torch.float32": AccuracyStandard(1e-3, 0)},
    )


def _assert_decode_accuracy(actual, expected):
    if actual.dtype == torch.bfloat16:
        assert_accuracy(actual, expected)
    else:
        _assert_original_standard(actual, expected)


@pytest.mark.parametrize(
    "shape,has_bias",
    [
        ((16, 1024, 3, 1), True),
        ((32, 1024, 3, 1), False),
        ((32, 2048, 3, 1), True),
        ((64, 2048, 3, 1), False),
        ((16, 1024, 4, 1), True),
        ((32, 1024, 4, 1), False),
        ((32, 2048, 4, 1), True),
        ((64, 2048, 4, 1), False),
    ],
)
def test_decode(shape, has_bias):
    from sgl_kernel_npu.operators.mamba import causal_conv1d_update

    kwargs = generate_data(shape, torch.float16, has_bias, False)
    _check(causal_conv1d_update, kwargs, shape, original_standard=True)


def _check(operator, kwargs, shape, original_standard):
    impl, impl_ref = get_test_impls()
    executor = make_executor(operator, kwargs=kwargs)
    if not get_skip_acc_check():
        require_distinct_impls(operator, impl, impl_ref)
        reference = {
            key: value.clone() if isinstance(value, torch.Tensor) else value
            for key, value in kwargs.items()
        }
        expected = operator(**reference, impl=impl_ref)
        actual = executor()
        if kwargs["num_accepted_tokens"] is not None:
            assert actual.data_ptr() == kwargs["x"].data_ptr()
        if original_standard:
            _assert_original_standard(actual, expected)
        else:
            assert_accuracy(actual, expected)
        assert_accuracy(
            kwargs["conv_state"],
            reference["conv_state"],
            standard={str(kwargs["conv_state"].dtype): AccuracyStandard(0, 0)},
        )
        if kwargs["intermediate_conv_window"] is not None:
            assert_accuracy(
                kwargs["intermediate_conv_window"],
                reference["intermediate_conv_window"],
                standard={str(kwargs["conv_state"].dtype): AccuracyStandard(0, 0)},
            )
        executor.accuracy_checked = True
    # State and input restoration are included in this stateful end-to-end measurement.
    initial = generate_data(
        shape,
        kwargs["x"].dtype,
        kwargs["bias"] is not None,
        kwargs["num_accepted_tokens"] is not None,
    )

    def run():
        kwargs["x"].copy_(initial["x"])
        kwargs["conv_state"].copy_(initial["conv_state"])
        return executor()

    run.func = executor.func
    run.impl, run.impl_ref, run.accuracy_checked = (
        executor.impl,
        executor.impl_ref,
        executor.accuracy_checked,
    )
    check_performance(run, enable_perf=shape in perf_shape)


@pytest.mark.parametrize(
    "shape,dtype",
    [pytest.param((1, 1024, 4, 4), torch.float16, id="speculative-four-tokens")],
)
def test_speculative(shape, dtype):
    from sgl_kernel_npu.operators.mamba import causal_conv1d_update

    kwargs = generate_data(shape, dtype, True, True)
    _check(causal_conv1d_update, kwargs, shape, original_standard=False)


@pytest.mark.parametrize(
    "indices_list,pad_slot_id",
    [
        pytest.param([-1, 0, 2, -1], -1, id="mixed-default-pad-with-slot0"),
        pytest.param([-1, -1, -1, -1], -1, id="all-default-pad"),
        pytest.param([999, 0, 3, 999], 999, id="custom-sentinel"),
        pytest.param([0, 4], -1, id="boundary-slots"),
        pytest.param(None, -1, id="none-indices"),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("non_contiguous_mtp_view", [False, True])
def test_decode_padding_and_layouts(
    indices_list, pad_slot_id, dtype, non_contiguous_mtp_view
):
    from sgl_kernel_npu.operators.mamba import causal_conv1d_update

    batch = len(indices_list) if indices_list is not None else 4
    dim, width, pool = 1024, 4, 5
    torch.manual_seed(42)
    x = torch.randn(batch, dim, dtype=dtype)
    if non_contiguous_mtp_view:
        backing = torch.randn(pool, width, dim, dtype=dtype)
        state = backing[:, -(width - 1) :, :].transpose(1, 2)
    else:
        state = torch.randn(pool, width - 1, dim, dtype=dtype).transpose(1, 2)
    weight = torch.randn(dim, width, dtype=dtype)
    bias = torch.randn(dim, dtype=dtype)
    indices = (
        torch.tensor(indices_list, dtype=torch.int32)
        if indices_list is not None
        else None
    )

    ref_x = x.clone()
    ref_state = state.clone()
    orig_last_slot = state[-1].clone()
    orig_pad_rows = x.clone()

    expected = causal_conv1d_update(
        ref_x,
        ref_state,
        weight,
        bias=bias,
        activation="silu",
        conv_state_indices=indices,
        pad_slot_id=pad_slot_id,
        impl="torch_native",
    )
    actual = causal_conv1d_update(
        x,
        state,
        weight,
        bias=bias,
        activation="silu",
        conv_state_indices=indices,
        pad_slot_id=pad_slot_id,
        impl="triton",
    )

    # Explicit impl="triton" runs the Triton kernel (in-place on x) rather than PyTorch decode.
    assert actual.data_ptr() == x.data_ptr()
    _assert_decode_accuracy(actual, expected)
    assert_accuracy(
        state,
        ref_state,
        standard={str(state.dtype): AccuracyStandard(0, 0)},
    )
    if indices_list is not None and (pool - 1) not in indices_list:
        assert torch.equal(state[-1], orig_last_slot)
        assert torch.equal(ref_state[-1], orig_last_slot)
    if indices_list is not None:
        for row_idx, slot in enumerate(indices_list):
            if slot == pad_slot_id:
                assert torch.equal(actual[row_idx], orig_pad_rows[row_idx])
                assert torch.equal(expected[row_idx], orig_pad_rows[row_idx])


def test_decode_npu_graph_replay():
    from sgl_kernel_npu.operators.mamba import causal_conv1d_update

    if not hasattr(torch, "npu") or not hasattr(torch.npu, "NPUGraph"):
        pytest.skip("NPUGraph is unavailable in this environment")

    dim, width, pool = 1024, 4, 6
    indices_list = [-1, 0, 2, -1]
    batch = len(indices_list)
    torch.manual_seed(7)

    backing = torch.randn(pool, width, dim, dtype=torch.bfloat16)
    state_graph = backing[:, -(width - 1) :, :].transpose(1, 2)
    x_graph = torch.randn(batch, dim, dtype=torch.bfloat16)
    weight = torch.randn(dim, width, dtype=torch.bfloat16)
    bias = torch.randn(dim, dtype=torch.bfloat16)
    indices = torch.tensor(indices_list, dtype=torch.int32)

    x_init = x_graph.clone()
    state_init = state_graph.clone()

    # Warmup before capture
    causal_conv1d_update(
        x_graph.clone(),
        state_graph.clone(),
        weight,
        bias=bias,
        activation="silu",
        conv_state_indices=indices,
        pad_slot_id=-1,
        impl="triton",
    )
    torch.npu.synchronize()

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        out_graph = causal_conv1d_update(
            x_graph,
            state_graph,
            weight,
            bias=bias,
            activation="silu",
            conv_state_indices=indices,
            pad_slot_id=-1,
            impl="triton",
        )

    # Reset inputs and replay once, then verify against eager torch_native.
    x_graph.copy_(x_init)
    state_graph.copy_(state_init)
    graph.replay()
    torch.npu.synchronize()

    ref_state = state_init.clone()
    expected = causal_conv1d_update(
        x_init.clone(),
        ref_state,
        weight,
        bias=bias,
        activation="silu",
        conv_state_indices=indices,
        pad_slot_id=-1,
        impl="torch_native",
    )
    _assert_decode_accuracy(out_graph, expected)
    assert_accuracy(
        state_graph,
        ref_state,
        standard={str(state_graph.dtype): AccuracyStandard(0, 0)},
    )
    assert torch.equal(state_graph[-1], state_init[-1])
