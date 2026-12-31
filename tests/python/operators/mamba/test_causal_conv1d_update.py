import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.common import get_skip_acc_check
from tests.python.utils.performance import check_performance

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
    _check(causal_conv1d_update, kwargs, shape)


def _check(operator, kwargs, shape):
    mutable_kwargs = ["conv_state"]
    if kwargs["num_accepted_tokens"] is not None:
        mutable_kwargs.append("x")
    if kwargs["intermediate_conv_window"] is not None:
        mutable_kwargs.append("intermediate_conv_window")
    executor = check_accuracy(
        operator,
        kwargs=kwargs,
        mutable_kwargs=tuple(mutable_kwargs),
    )
    check_performance(executor, enable_perf=shape in perf_shape)


@pytest.mark.parametrize(
    "shape,dtype",
    [pytest.param((1, 1024, 4, 4), torch.float16, id="speculative-four-tokens")],
)
def test_speculative(shape, dtype):
    from sgl_kernel_npu.operators.mamba import causal_conv1d_update

    kwargs = generate_data(shape, dtype, True, True)
    _check(causal_conv1d_update, kwargs, shape)


@pytest.mark.parametrize(
    "dtype,pad_slot_id,extra",
    [
        pytest.param(torch.bfloat16, -1, 2, id="bf16-pad-neg1-extra2"),
        pytest.param(
            torch.bfloat16,
            0,
            2,
            id="bf16-pad-0-extra2",
            marks=pytest.mark.extra_checks,
        ),
        pytest.param(
            torch.bfloat16,
            7,
            2,
            id="bf16-pad-last-extra2",
            marks=pytest.mark.extra_checks,
        ),
        pytest.param(
            torch.bfloat16,
            99999,
            2,
            id="bf16-pad-oob-extra2",
            marks=pytest.mark.extra_checks,
        ),
        pytest.param(
            torch.float16,
            -1,
            0,
            id="fp16-pad-neg1-extra0",
            marks=pytest.mark.extra_checks,
        ),
        pytest.param(
            torch.float32,
            -1,
            2,
            id="fp32-pad-neg1-extra2",
            marks=pytest.mark.extra_checks,
        ),
    ],
)
def test_decode_graph_padding(dtype, pad_slot_id, extra):
    impl = "auto"
    if not get_skip_acc_check():
        from sgl_kernel_npu.operators.mamba import causal_conv1d_update

        torch.manual_seed(125 + extra)
        x = torch.randn(4, 128, dtype=dtype, device="npu")
        weight = torch.randn(128, 4, dtype=dtype, device=x.device)
        initial = torch.randn(2, 8, 3 + extra, 128, dtype=dtype, device=x.device)
        backing = initial.clone()
        state = backing[1, :, -3:, :].transpose(1, 2)
        indices = torch.tensor(
            [1, pad_slot_id, 3, 5], dtype=torch.int32, device=x.device
        )
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            out = causal_conv1d_update(
                x,
                state,
                weight,
                conv_state_indices=indices,
                pad_slot_id=pad_slot_id,
                impl=impl,
            )
        candidate = 0 if pad_slot_id != 0 else 6
        last_slot = 7 if pad_slot_id != 7 else 5
        patterns = (
            [1, pad_slot_id, 3, candidate],
            [pad_slot_id, last_slot, 3, candidate],
            [candidate, 2, 3, 4],
            [pad_slot_id] * 4,
        )
        for pattern in patterns:
            backing.copy_(initial)
            indices.copy_(torch.tensor(pattern, dtype=torch.int32, device=x.device))
            expected_backing = initial.clone()
            expected_state = expected_backing[1, :, -3:, :].transpose(1, 2)
            rows = [row for row, slot in enumerate(pattern) if slot != pad_slot_id]
            if rows:
                rows_t = torch.tensor(rows, device=x.device)
                expected = causal_conv1d_update(
                    x.index_select(0, rows_t),
                    expected_state,
                    weight,
                    conv_state_indices=indices.index_select(0, rows_t),
                    pad_slot_id=None,
                    impl=impl,
                )
            graph.replay()
            torch.npu.synchronize()
            torch.testing.assert_close(backing, expected_backing, rtol=0, atol=0)
            if rows:
                torch.testing.assert_close(out[rows], expected, rtol=0, atol=0)


@pytest.mark.extra_checks
@pytest.mark.parametrize("shape", [(0, 128), (0, 128, 1)])
@pytest.mark.parametrize("indices_present", [True, False])
def test_decode_empty_batch(shape, indices_present):
    impl = "auto"
    if not get_skip_acc_check():
        from sgl_kernel_npu.operators.mamba import causal_conv1d_update

        x = torch.empty(shape, dtype=torch.float16, device="npu")
        weight = torch.randn(128, 4, dtype=x.dtype, device=x.device)
        state = torch.randn(2, 128, 3, dtype=x.dtype, device=x.device)
        original = state.clone()
        indices = (
            torch.empty(0, dtype=torch.int32, device=x.device)
            if indices_present
            else None
        )
        out = causal_conv1d_update(
            x, state, weight, conv_state_indices=indices, impl=impl
        )
        assert out.shape == x.shape and out.dtype == x.dtype and out.device == x.device
        torch.testing.assert_close(state, original, rtol=0, atol=0)


@pytest.mark.extra_checks
def test_decode_without_state_indices():
    if not get_skip_acc_check():
        from sgl_kernel_npu.operators.mamba import causal_conv1d_update

        x = torch.randn(2, 128, device="npu")
        weight = torch.randn(128, 4, device=x.device)
        initial = torch.randn(4, 3, 128, device=x.device)
        state = initial.clone().transpose(1, 2)
        expected_state = initial.clone().transpose(1, 2)
        expected = causal_conv1d_update(
            x,
            expected_state,
            weight,
            conv_state_indices=torch.arange(2, device=x.device),
            pad_slot_id=None,
        )
        actual = causal_conv1d_update(x, state, weight)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(state, expected_state, rtol=0, atol=0)


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "window_start,dtype",
    [
        pytest.param(0, torch.float16, id="start0-fp16"),
        pytest.param(1, torch.bfloat16, id="start1-bf16"),
        pytest.param(2, torch.float32, id="start2-fp32"),
    ],
)
def test_decode_graph_state_view_with_storage_offset(window_start, dtype):
    if not get_skip_acc_check():
        from sgl_kernel_npu.operators.mamba import causal_conv1d_update

        torch.manual_seed(800 + window_start)
        x = torch.randn(4, 128, dtype=dtype, device="npu")
        weight = torch.randn(128, 4, dtype=dtype, device=x.device)
        initial = torch.randn(2, 8, 5, 128, dtype=dtype, device=x.device)
        backing = initial.clone()
        state = backing[1, 1:7, window_start : window_start + 3, :].transpose(1, 2)
        indices = torch.tensor([0, -1, 2, 5], dtype=torch.int32, device=x.device)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            out = causal_conv1d_update(x, state, weight, conv_state_indices=indices)
        for pattern in ([0, -1, 2, 5], [-1, 5, -1, 0], [-1] * 4):
            backing.copy_(initial)
            indices.copy_(torch.tensor(pattern, dtype=torch.int32, device=x.device))
            expected_backing = initial.clone()
            for row, slot in enumerate(pattern):
                if slot != -1:
                    expected_backing[
                        1, 1 + slot, window_start : window_start + 2, :
                    ] = initial[1, 1 + slot, window_start + 1 : window_start + 3, :]
                    expected_backing[1, 1 + slot, window_start + 2, :] = x[row]
            graph.replay()
            torch.npu.synchronize()
            torch.testing.assert_close(backing, expected_backing, rtol=0, atol=0)
            rows = [row for row, slot in enumerate(pattern) if slot != -1]
            if rows:
                input_history = torch.stack(
                    [
                        initial[
                            1, 1 + pattern[row], window_start : window_start + 3, :
                        ].T
                        for row in rows
                    ]
                )
                signal = torch.cat((input_history, x[rows].unsqueeze(-1)), dim=-1)
                expected_out = (signal.float() * weight.float()).sum(-1).to(dtype)
                torch.testing.assert_close(
                    out[rows], expected_out, rtol=0.02, atol=0.02
                )


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "indices,expected_indices,pad_slot_id",
    [([-1, 1], [3, 1], None), ([-2, -1], [2, -1], -1)],
)
def test_decode_negative_index_without_padding(indices, expected_indices, pad_slot_id):
    if not get_skip_acc_check():
        from sgl_kernel_npu.operators.mamba import causal_conv1d_update

        x = torch.randn(2, 128, device="npu")
        weight = torch.randn(128, 4, device=x.device)
        initial = torch.randn(4, 128, 3, device=x.device)
        state, expected_state = initial.clone(), initial.clone()
        negative = torch.tensor(indices, device=x.device, dtype=torch.int32)
        positive = torch.tensor(expected_indices, device=x.device, dtype=torch.int32)
        expected = causal_conv1d_update(
            x,
            expected_state,
            weight,
            conv_state_indices=positive,
            pad_slot_id=pad_slot_id,
        )
        actual = causal_conv1d_update(
            x, state, weight, conv_state_indices=negative, pad_slot_id=pad_slot_id
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(state, expected_state, rtol=0, atol=0)


@pytest.mark.extra_checks
def test_decode_rejects_float_indices():
    from sgl_kernel_npu.operators.mamba import causal_conv1d_update

    x = torch.ones(1, 128, dtype=torch.float16, device="npu")
    state = x.new_zeros(2, 128, 3)
    indices = torch.tensor([1.9], device=x.device)
    with pytest.raises(TypeError, match="conv_state_indices"):
        causal_conv1d_update(
            x, state, x.new_ones(128, 4), conv_state_indices=indices, impl="auto"
        )
    torch.testing.assert_close(state, torch.zeros_like(state))


@pytest.mark.extra_checks
def test_decode_all_padding_empty_pool():
    from sgl_kernel_npu.operators.mamba import causal_conv1d_update

    x = torch.ones(2, 128, dtype=torch.float16, device="npu")
    state = x.new_empty(0, 128, 3)
    indices = torch.full((2,), 7, dtype=torch.int32, device=x.device)
    out = causal_conv1d_update(
        x,
        state,
        x.new_ones(128, 4),
        conv_state_indices=indices,
        pad_slot_id=7,
        impl="auto",
    )
    torch.testing.assert_close(out, torch.zeros_like(x))


@pytest.mark.extra_checks
def test_decode_non_padding_empty_pool_raises():
    from sgl_kernel_npu.operators.mamba import causal_conv1d_update

    x = torch.ones(2, 128, dtype=torch.float16, device="npu")
    state = x.new_empty(0, 128, 3)
    indices = torch.tensor([7, 0], dtype=torch.int32, device=x.device)
    with pytest.raises(IndexError, match="empty conv_state pool"):
        causal_conv1d_update(
            x,
            state,
            x.new_ones(128, 4),
            conv_state_indices=indices,
            pad_slot_id=7,
            impl="auto",
        )
