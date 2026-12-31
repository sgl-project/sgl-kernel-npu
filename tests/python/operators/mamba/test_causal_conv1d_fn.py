from itertools import accumulate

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
        expected = torch.empty_like(x)
        final = states.clone()
        for request in range(shape[0]):
            begin, end = int(starts[request]), int(starts[request + 1])
            slot = int(slots[request])
            history = states[slot] if initial else torch.zeros_like(states[slot])
            signal = torch.cat((history, x[:, begin:end]), -1)
            windows = signal.unfold(-1, shape[-1], 1)
            value = (windows.float() * weight[:, None].float()).sum(-1) + bias[
                :, None
            ].float()
            value = value.to(x.dtype)
            expected[:, begin:end] = value if activation is None else F.silu(value)
            final[slot] = signal[:, -(shape[-1] - 1) :]
        actual = executor()
        assert_accuracy(actual, expected)
        assert_accuracy(
            states, final, standard={str(states.dtype): AccuracyStandard(0, 0)}
        )
        executor.accuracy_checked = True
    check_performance(executor, enable_perf=shape in perf_shape)


@pytest.mark.parametrize(
    "width,lengths,flags",
    [
        pytest.param(4, [1, 2, 3], [True, False, True], id="width-4-mixed-alternating"),
        pytest.param(
            2,
            [1, 2, 3],
            [False, False, False],
            id="width-2-all-cold",
            marks=pytest.mark.extra_checks,
        ),
        pytest.param(
            3,
            [1, 2, 3],
            [True, True, True],
            id="width-3-all-warm",
            marks=pytest.mark.extra_checks,
        ),
        pytest.param(
            4,
            [5, 2, 4],
            [True, False, True],
            id="width-4-mixed-longest-first",
            marks=pytest.mark.extra_checks,
        ),
        pytest.param(
            2,
            [1, 2, 3],
            [True, False, True],
            id="width-2-mixed-alternating",
            marks=pytest.mark.extra_checks,
        ),
    ],
)
def test_mixed_initial_state_history(width, lengths, flags):
    """Cold rows in a warm batch must save their own last width-1 inputs."""
    if not get_skip_acc_check():
        from sgl_kernel_npu.operators.mamba import causal_conv1d_fn

        torch.manual_seed(1000 * width + sum(lengths))
        dim, batch = 8, len(lengths)
        weight = torch.randn(dim, width, dtype=torch.float32)
        bias = torch.randn(dim, dtype=torch.float32)
        cache = torch.randn(batch + 1, dim, width - 1, dtype=torch.float32)
        starts = torch.tensor([0] + list(accumulate(lengths)), dtype=torch.int32)
        slots = list(range(batch))
        x = torch.randn(dim, int(starts[-1]), dtype=torch.float32)

        expected_out = torch.zeros_like(x)
        expected_cache = cache.clone()
        for request in range(batch):
            begin, end = int(starts[request]), int(starts[request + 1])
            history = (
                cache[slots[request]].clone()
                if flags[request]
                else torch.zeros(dim, width - 1)
            )
            signal = torch.cat((history, x[:, begin:end]), dim=-1)
            expected_out[:, begin:end] = F.conv1d(
                signal.unsqueeze(0), weight.unsqueeze(1), bias, groups=dim
            )[0]
            expected_cache[slots[request]] = signal[:, -(width - 1) :]

        actual = causal_conv1d_fn(
            x,
            weight,
            bias,
            query_start_loc=starts,
            cache_indices=torch.tensor(slots, dtype=torch.int32),
            has_initial_state=torch.tensor(flags),
            conv_states=cache,
            activation=None,
        )
        assert_accuracy(actual, expected_out)
        assert_accuracy(
            cache, expected_cache, standard={str(cache.dtype): AccuracyStandard(0, 0)}
        )
