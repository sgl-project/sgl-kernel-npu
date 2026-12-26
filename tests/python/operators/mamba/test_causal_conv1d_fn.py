import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F

from tests.python.utils.accuracy import assert_accuracy
from tests.python.utils.common import (
    get_skip_acc_check,
    get_test_impls,
    make_executor,
    require_test_impl,
)
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

perf_shape = [(4, 1024, 17, 4)]


def generate_data(shape, initial, dtype=torch.float16, lengths=None):
    batch, dim, tokens, width = shape
    torch.manual_seed(42)
    if lengths is None:
        lengths = [tokens - i for i in range(batch)]
    starts = (
        torch.tensor([0] + list(lengths), dtype=torch.int32).cumsum(0).to(torch.int32)
    )
    x = torch.randn(dim, sum(lengths), dtype=dtype)
    weight = torch.randn(dim, width, dtype=dtype)
    bias = torch.randn(dim, dtype=dtype)
    states = torch.randn(batch + 1, dim, width - 1, dtype=dtype)
    slots = torch.arange(batch, dtype=torch.int32).flip(0)
    if initial is None:
        flags = None
    elif isinstance(initial, bool):
        flags = torch.full((batch,), initial, dtype=torch.bool)
    else:
        flags = torch.tensor(initial, dtype=torch.bool)
    return (x, weight, bias, starts, slots, flags, states)


def _reference_causal_conv1d_fn(
    x, weight, bias, starts, slots, flags, states, activation
):
    width = weight.shape[1]
    expected = torch.empty_like(x)
    final = states.clone()
    for request in range(len(slots)):
        begin, end = int(starts[request]), int(starts[request + 1])
        slot = int(slots[request])
        use_init = bool(flags[request]) if flags is not None else False
        history = states[slot] if use_init else torch.zeros_like(states[slot])
        signal = torch.cat((history, x[:, begin:end]), -1)
        windows = signal.unfold(-1, width, 1)
        value = (windows.float() * weight[:, None].float()).sum(-1)
        if bias is not None:
            value = value + bias[:, None].float()
        value = value.to(x.dtype)
        expected[:, begin:end] = value if activation is None else F.silu(value)
        final[slot] = signal[:, -(width - 1) :]
    return expected, final


@pytest.mark.parametrize(
    "shape,initial,activation",
    [
        pytest.param((4, 1024, 17, 4), True, "silu", id="varlen-initial-state"),
        pytest.param((1, 128, 1, 3), False, None, id="single-token-zero-state"),
    ],
)
def test_causal_conv1d_fn(shape, initial, activation):
    from sgl_kernel_npu.operators.mamba import causal_conv1d_fn

    args = generate_data(shape, initial)
    impl, _ = get_test_impls()
    require_test_impl(causal_conv1d_fn, impl)
    executor = make_executor(
        causal_conv1d_fn, args=args, kwargs={"activation": activation}
    )
    if not get_skip_acc_check():
        # This API is already PyTorch-only. Compare explicit temporal windows, not the same registered function twice.
        x, weight, bias, starts, slots, flags, states = args
        expected, final = _reference_causal_conv1d_fn(
            x, weight, bias, starts, slots, flags, states, activation
        )
        actual = executor()
        assert_accuracy(actual, expected)
        assert_accuracy(
            states, final, standard={str(states.dtype): AccuracyStandard(0, 0)}
        )
        executor.accuracy_checked = True
    check_performance(executor, enable_perf=shape in perf_shape)


@pytest.mark.parametrize(
    "lengths,initial,width,dtype,activation",
    [
        pytest.param(
            (2, 4),
            (True, False),
            4,
            torch.bfloat16,
            "silu",
            id="mixed-cached-first-long-fresh-w4-bf16",
        ),
        pytest.param(
            (1, 5),
            (False, True),
            4,
            torch.float16,
            "silu",
            id="mixed-fresh-first-short-fresh-w4-fp16",
        ),
        pytest.param(
            (1, 3, 2, 7),
            (True, False, False, True),
            4,
            torch.float16,
            None,
            id="mixed-alternating-varied-lengths-w4-fp16",
        ),
        pytest.param(
            (1, 4),
            (True, False),
            2,
            torch.bfloat16,
            "silu",
            id="mixed-width2-bf16",
        ),
        pytest.param(
            (2, 5),
            (False, True),
            3,
            torch.float16,
            "silu",
            id="mixed-width3-fp16",
        ),
        pytest.param(
            (1, 4),
            None,
            4,
            torch.float16,
            None,
            id="no-initial-state-flags-w4-fp16",
        ),
    ],
)
def test_causal_conv1d_fn_mixed_initial_state(
    lengths,
    initial,
    width,
    dtype,
    activation,
):
    from sgl_kernel_npu.operators.mamba import causal_conv1d_fn

    shape = (len(lengths), 128, max(lengths), width)
    args = generate_data(shape, initial, dtype=dtype, lengths=lengths)
    impl, _ = get_test_impls()
    require_test_impl(causal_conv1d_fn, impl)
    executor = make_executor(
        causal_conv1d_fn, args=args, kwargs={"activation": activation}
    )
    if not get_skip_acc_check():
        x, weight, bias, starts, slots, flags, states = args
        expected, final = _reference_causal_conv1d_fn(
            x, weight, bias, starts, slots, flags, states, activation
        )
        actual = executor()
        assert_accuracy(actual, expected)
        assert_accuracy(
            states, final, standard={str(states.dtype): AccuracyStandard(0, 0)}
        )
        executor.accuracy_checked = True
    check_performance(executor, enable_perf=False)


def test_causal_conv1d_fn_mixed_prefill_continuation():
    """Verify a fresh row in a mixed batch saves trailing tokens for follow-up decode."""
    from sgl_kernel_npu.operators.mamba import causal_conv1d_fn

    impl, _ = get_test_impls()
    require_test_impl(causal_conv1d_fn, impl)
    if get_skip_acc_check():
        return

    dim, width = 16, 4
    dtype = torch.float16
    exact = {str(dtype): AccuracyStandard(0, 0)}
    weight = torch.ones((dim, width), dtype=dtype)

    # Slot 0 holds cached history [10, 20, 30]; slot 2 has stale garbage that
    # must be ignored by the fresh row and overwritten with [2, 3, 4].
    states = torch.full((4, dim, width - 1), 77.0, dtype=dtype)
    states[0] = torch.tensor([10.0, 20.0, 30.0], dtype=dtype)
    states[2] = torch.tensor([99.0, 99.0, 99.0], dtype=dtype)

    x_prefill = (
        torch.tensor([40.0, 50.0, 1.0, 2.0, 3.0, 4.0], dtype=dtype)
        .unsqueeze(0)
        .repeat(dim, 1)
    )
    starts = torch.tensor([0, 2, 6], dtype=torch.int32)
    slots = torch.tensor([0, 2], dtype=torch.int32)
    flags = torch.tensor([True, False], dtype=torch.bool)

    out_prefill = causal_conv1d_fn(
        x_prefill,
        weight,
        None,
        starts,
        slots,
        flags,
        states,
        activation=None,
        impl=impl,
    )

    expected_prefill = (
        torch.tensor([100.0, 140.0, 1.0, 3.0, 6.0, 10.0], dtype=dtype)
        .unsqueeze(0)
        .repeat(dim, 1)
    )
    expected_states = torch.full((4, dim, width - 1), 77.0, dtype=dtype)
    expected_states[0] = torch.tensor([30.0, 40.0, 50.0], dtype=dtype)
    expected_states[2] = torch.tensor([2.0, 3.0, 4.0], dtype=dtype)
    assert_accuracy(out_prefill, expected_prefill)
    assert_accuracy(states, expected_states, standard=exact)

    # A 1-token continuation with input 5 for the fresh row must read [2, 3, 4]
    # and yield 2 + 3 + 4 + 5 = 14 (not 0 + 0 + 1 + 5 = 6).
    x_next = torch.tensor([60.0, 5.0], dtype=dtype).unsqueeze(0).repeat(dim, 1)
    starts_next = torch.tensor([0, 1, 2], dtype=torch.int32)
    flags_next = torch.tensor([True, True], dtype=torch.bool)

    out_next = causal_conv1d_fn(
        x_next,
        weight,
        None,
        starts_next,
        slots,
        flags_next,
        states,
        activation=None,
        impl=impl,
    )

    expected_next = torch.tensor([180.0, 14.0], dtype=dtype).unsqueeze(0).repeat(dim, 1)
    expected_states_next = torch.full((4, dim, width - 1), 77.0, dtype=dtype)
    expected_states_next[0] = torch.tensor([40.0, 50.0, 60.0], dtype=dtype)
    expected_states_next[2] = torch.tensor([3.0, 4.0, 5.0], dtype=dtype)
    assert_accuracy(out_next, expected_next)
    assert_accuracy(states, expected_states_next, standard=exact)
