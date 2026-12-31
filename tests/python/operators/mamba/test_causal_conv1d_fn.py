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


def generate_data(shape, initial):
    batch, dim, tokens, width = shape
    torch.manual_seed(42)
    lengths = [tokens - i for i in range(batch)]
    starts = torch.tensor([0] + lengths, dtype=torch.int32).cumsum(0).to(torch.int32)
    x = torch.randn(dim, sum(lengths), dtype=torch.float16)
    weight = torch.randn(dim, width, dtype=torch.float16)
    bias = torch.randn(dim, dtype=torch.float16)
    states = torch.randn(batch + 1, dim, width - 1, dtype=torch.float16)
    slots = torch.arange(batch, dtype=torch.int32).flip(0)
    flags = torch.full((batch,), initial, dtype=torch.bool)
    return (x, weight, bias, starts, slots, flags, states)


def _reference_varlen(
    x, weight, bias, starts, slots, flags, states, activation, pad_slot_id=-1
):
    dim, width = weight.shape
    expected = torch.zeros_like(x)
    final = states.clone() if states is not None else None
    batch = starts.shape[0] - 1
    for request in range(batch):
        begin, end = int(starts[request]), int(starts[request + 1])
        slot = int(slots[request]) if slots is not None else request
        is_pad = slots is not None and pad_slot_id is not None and slot == pad_slot_id
        use_init = (
            bool(flags[request])
            if (flags is not None and states is not None and not is_pad)
            else False
        )
        history = (
            states[slot]
            if use_init
            else torch.zeros(dim, width - 1, dtype=x.dtype, device=x.device)
        )
        signal = torch.cat((history, x[:, begin:end]), -1)
        if end > begin:
            windows = signal.unfold(-1, width, 1)
            value = (windows.float() * weight[:, None].float()).sum(-1)
            if bias is not None:
                value = value + bias[:, None].float()
            value = value.to(x.dtype)
            expected[:, begin:end] = value if activation is None else F.silu(value)
        if final is not None and not is_pad:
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
        x, weight, bias, starts, slots, flags, states = args
        expected, final = _reference_varlen(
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
    "lengths,dim,width,dtype,use_bias,flags_list,activation,tail_pad,use_pad_slot",
    [
        pytest.param(
            [1, 2, 3, 4, 65],
            512,
            4,
            torch.bfloat16,
            True,
            [True, False, True, False, True],
            "silu",
            0,
            False,
            id="mixed-init-short-bf16",
        ),
        pytest.param(
            [5, 0, 10, 2],
            512,
            4,
            torch.bfloat16,
            True,
            [True, True, False, True],
            "silu",
            7,
            True,
            id="pad-slot-and-tail-bf16",
        ),
        pytest.param(
            [1, 5, 0, 12],
            256,
            2,
            torch.float32,
            False,
            [True, False, True, True],
            "silu",
            0,
            False,
            id="width2-nobias-fp32",
        ),
    ],
)
def test_causal_conv1d_fn_triton_edge_cases(
    lengths, dim, width, dtype, use_bias, flags_list, activation, tail_pad, use_pad_slot
):
    from sgl_kernel_npu.operators.mamba import causal_conv1d_fn

    require_test_impl(causal_conv1d_fn, "triton")
    torch.manual_seed(42)
    batch = len(lengths)
    starts = torch.tensor([0] + lengths, dtype=torch.int32).cumsum(0).to(torch.int32)
    x = torch.randn(dim, sum(lengths) + tail_pad, dtype=dtype)
    weight = torch.randn(dim, width, dtype=dtype)
    bias = torch.randn(dim, dtype=dtype) if use_bias else None
    states = torch.randn(batch + 2, dim, width - 1, dtype=dtype)
    slots = torch.arange(batch, dtype=torch.int32).flip(0)
    if use_pad_slot:
        slots[1] = -1
        slots[3] = -1
    flags = torch.tensor(flags_list, dtype=torch.bool)
    args = (x, weight, bias, starts, slots, flags, states)
    executor = make_executor(
        causal_conv1d_fn,
        args=args,
        kwargs={"activation": activation, "impl": "triton"},
    )
    if not get_skip_acc_check():
        expected, final = _reference_varlen(
            x, weight, bias, starts, slots, flags, states, activation
        )
        actual = executor()
        assert_accuracy(actual, expected)
        assert_accuracy(
            states, final, standard={str(states.dtype): AccuracyStandard(0, 0)}
        )
        executor.accuracy_checked = True


def test_causal_conv1d_fn_triton_npu_graph():
    from sgl_kernel_npu.operators.mamba import causal_conv1d_fn

    require_test_impl(causal_conv1d_fn, "triton")
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("NPU not available for NPU Graph test")

    torch.manual_seed(123)
    dim, width = 1024, 4
    starts = torch.tensor([0, 32, 64, 96, 128], dtype=torch.int32, device="npu")
    x = torch.randn(dim, 128, dtype=torch.bfloat16, device="npu")
    weight = torch.randn(dim, width, dtype=torch.bfloat16, device="npu")
    bias = torch.randn(dim, dtype=torch.bfloat16, device="npu")
    states_init = torch.randn(6, dim, width - 1, dtype=torch.bfloat16, device="npu")
    slots = torch.tensor([3, 1, 4, 0], dtype=torch.int32, device="npu")
    flags = torch.tensor([True, False, True, True], dtype=torch.bool, device="npu")

    _ = causal_conv1d_fn(
        x,
        weight,
        bias,
        starts,
        slots,
        flags,
        states_init.clone(),
        activation="silu",
        impl="triton",
    )
    torch.npu.synchronize()

    graph = torch.npu.NPUGraph()
    states_cap = states_init.clone()
    with torch.npu.graph(graph):
        out_cap = causal_conv1d_fn(
            x,
            weight,
            bias,
            starts,
            slots,
            flags,
            states_cap,
            activation="silu",
            impl="triton",
        )
    states_cap.copy_(states_init)
    graph.replay()
    torch.npu.synchronize()

    expected, final = _reference_varlen(
        x, weight, bias, starts, slots, flags, states_init.clone(), "silu"
    )
    assert_accuracy(out_cap, expected)
    assert_accuracy(
        states_cap, final, standard={str(states_cap.dtype): AccuracyStandard(0, 0)}
    )
