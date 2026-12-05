import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.common import get_test_impls, require_test_impl
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

# Representative Nemotron-3 Nano BF16 prefill, TP1, with a partial tail.
PERF_CUMSUM = (1, 1027, 96, 256)  # batch, tokens, heads, chunk
PERF_BMM = (1, 1027, 8, 128, 256)  # batch, tokens, groups, state width, chunk
PERF_PASSING = (1, 1027, 96, 80 * 128, 256)  # batch, tokens, heads, state, chunk
FP32 = {"torch.float32": AccuracyStandard(2e-4, 2e-5)}


def generate_cumsum_data(shape, mode):
    batch, seqlen, heads, _ = shape
    torch.npu.manual_seed(42)
    dt = torch.randn(batch, seqlen, heads)
    A = -torch.rand(heads)
    bias = None
    if mode != "defaults":
        bias = torch.linspace(-0.5, 0.5, heads)
        if seqlen >= 4:
            dt[0, :4, 0] = torch.tensor([-18.0, 19.999, 20, 20.001]) - bias[0]
    return dt, A, bias


@pytest.mark.parametrize("shape", [PERF_CUMSUM, (2, 107, 7, 96), (1, 1, 1, 1)])
@pytest.mark.parametrize("mode", ["defaults", "softplus", "clipped"])
def test_ssd_chunk_cumsum(shape, mode):
    from sgl_kernel_npu.operators.mamba import ssd_chunk_cumsum_fwd

    dt, A, bias = generate_cumsum_data(shape, mode)
    options = {}
    if mode != "defaults":
        options.update(dt_bias=bias, dt_softplus=True)
    if mode == "clipped":
        options["dt_limit"] = (0.15, 1.25)
    executor = check_accuracy(
        ssd_chunk_cumsum_fwd, (dt, A, shape[-1]), kwargs=options, standard=FP32
    )
    check_performance(executor, enable_perf=shape == PERF_CUMSUM and mode == "softplus")


def test_ssd_cumsum_small_softplus_is_nonzero():
    from sgl_kernel_npu.operators.mamba import ssd_chunk_cumsum_fwd

    dt = torch.tensor([[[-18.0], [-10.0], [-5.0], [-4.0]]])
    A = torch.tensor([-1.0])
    impl, _ = get_test_impls()
    require_test_impl(ssd_chunk_cumsum_fwd, impl)
    decay, transformed = ssd_chunk_cumsum_fwd(dt, A, 4, dt_softplus=True, impl=impl)
    expected = torch.nn.functional.softplus(dt.cpu()).reshape(1, 1, 1, 4)
    torch.testing.assert_close(transformed.cpu(), expected, atol=0, rtol=1e-5)
    torch.testing.assert_close(decay.cpu(), -expected.cumsum(-1), atol=0, rtol=1e-5)


@pytest.mark.parametrize("late_step", [1e10, float("inf")], ids=["large", "infinite"])
def test_ssd_cumsum_late_step_preserves_prefix(late_step):
    from sgl_kernel_npu.operators.mamba import ssd_chunk_cumsum_fwd

    steps = torch.ones((1, 128, 3), dtype=torch.float32)
    steps[0, 63] = late_step
    A = -torch.ones(3, dtype=torch.float32)
    impl, _ = get_test_impls()
    require_test_impl(ssd_chunk_cumsum_fwd, impl)
    decay, _ = ssd_chunk_cumsum_fwd(steps, A, 128, impl=impl)
    expected = (-steps.cpu().transpose(1, 2)).cumsum(-1).unsqueeze(2)
    torch.testing.assert_close(decay.cpu(), expected, atol=0, rtol=1e-6)


def generate_bmm_data(shape, mask, strided):
    batch, seqlen, groups, width, _ = shape
    torch.npu.manual_seed(42)
    dims = (batch, seqlen, width) if not groups else (batch, seqlen, groups, width)
    a = torch.randn(dims, dtype=torch.bfloat16)
    b = torch.randn(dims, dtype=torch.bfloat16)
    if strided:
        a = a.repeat_interleave(2, dim=-1)[..., ::2]
        b = b.repeat_interleave(2, dim=1)[:, ::2]
    seq_idx = None
    if mask:
        seq_idx = (torch.arange(seqlen) // 23).expand(batch, -1).to(torch.int32)
    return a, b, seq_idx


@pytest.mark.parametrize("shape", [PERF_BMM, (2, 143, 0, 36, 96), (1, 67, 2, 32, 64)])
@pytest.mark.parametrize("mode", ["default", "masked", "causal", "masked_causal"])
def test_ssd_bmm(shape, mode):
    from sgl_kernel_npu.operators.mamba import ssd_bmm_chunk_fwd

    mask = mode.startswith("masked")
    causal = mode.endswith("causal")
    a, b, seq_idx = generate_bmm_data(shape, mask, shape[1] == 67)
    if mode == "default":
        args = (a, b, shape[-1])
    else:
        # SGLang passes causal fifth and output_dtype sixth.
        args = (a, b, shape[-1], seq_idx, causal, torch.float32)
    executor = check_accuracy(
        ssd_bmm_chunk_fwd,
        args,
        result_transform=torch.tril if causal else None,
        standard=FP32,
    )
    check_performance(executor, enable_perf=shape == PERF_BMM and mode == "masked")


@pytest.mark.parametrize(
    "a_dtype,b_dtype",
    [
        (torch.float32, torch.float32),
        (torch.float16, torch.float16),
        (torch.float32, torch.bfloat16),
    ],
)
def test_ssd_bmm_dot_dtype(a_dtype, b_dtype):
    from sgl_kernel_npu.operators.mamba import ssd_bmm_chunk_fwd

    # Small integer operands make both promotion and output dtype observable.
    a, b, _ = generate_bmm_data((1, 63, 0, 32, 64), False, False)
    a = a.float().round().to(a_dtype)
    b = b.float().round().to(b_dtype)
    check_accuracy(ssd_bmm_chunk_fwd, (a, b, 64), standard=FP32)


def generate_state_data(shape, mode):
    batch, seqlen, heads, dim, chunk_size = shape
    nchunks = (seqlen + chunk_size - 1) // chunk_size
    torch.npu.manual_seed(42)
    states = torch.randn(batch, nchunks, heads, dim, dtype=torch.bfloat16)
    increments = -torch.rand(batch, heads, nchunks, chunk_size) / chunk_size
    tail = seqlen % chunk_size
    if tail:
        increments[:, :, -1, tail:] = 0
    decay = increments.cumsum(-1)
    kwargs = {}
    if mode == "dense_warm":
        kwargs["initial_states"] = torch.randn(batch, heads, dim)
        kwargs["out_dtype"] = torch.float32
    if mode.startswith("packed"):
        # Requests start at positions 0, K and K+K+5.
        tokens = torch.arange(seqlen)
        seq_idx = tokens.ge(chunk_size).int() + tokens.ge(2 * chunk_size + 5).int()
        kwargs["seq_idx"] = seq_idx.unsqueeze(0)
        if mode == "packed_warm":
            kwargs["initial_states"] = torch.randn(3, heads, dim)
            kwargs["is_cont_batched"] = True
            kwargs["chunk_offsets"] = torch.tensor([0, 0, 0, 5], dtype=torch.int32)
            kwargs["chunk_size"] = chunk_size
    return states, decay, kwargs


@pytest.mark.parametrize(
    "shape,mode",
    [
        (PERF_PASSING, "zero"),
        (PERF_PASSING, "dense_warm"),
        ((2, 141, 2, 37, 128), "zero"),
        ((2, 141, 2, 37, 128), "dense_warm"),
        ((1, 269, 3, 37, 128), "packed_cold"),
        ((1, 269, 3, 37, 128), "packed_warm"),
    ],
)
def test_ssd_state_passing(shape, mode):
    from sgl_kernel_npu.operators.mamba import ssd_state_passing_fwd

    states, decay, kwargs = generate_state_data(shape, mode)
    executor = check_accuracy(
        ssd_state_passing_fwd, (states, decay), kwargs=kwargs, standard=FP32
    )
    check_performance(
        executor, enable_perf=shape == PERF_PASSING and mode == "dense_warm"
    )


@pytest.mark.parametrize("strided_input", ["states", "initial_states"])
def test_ssd_state_passing_strided_state_dim(strided_input):
    from sgl_kernel_npu.operators.mamba import ssd_state_passing_fwd

    states, decay, options = generate_state_data((2, 397, 4, 3073, 96), "dense_warm")
    if strided_input == "states":
        states = states.repeat_interleave(2, dim=-1)[..., ::2]
    else:
        initial = options["initial_states"]
        options["initial_states"] = initial.repeat_interleave(2, dim=-1)[..., ::2]
    check_accuracy(
        ssd_state_passing_fwd, (states, decay), kwargs=options, standard=FP32
    )


@pytest.mark.parametrize(
    "lengths, offsets",
    [
        ([1, 0, 7], [0, 1, 0]),
        ([1, 0, 7], [0, 1, 1, 0]),
        ([0, 7], [0, 0]),
        ([4, 0, 3, 0], [0, 0]),
        ([1, 0, 0, 7], [0, 1, 0]),
    ],
)
def test_ssd_packed_state_passing_empty_requests(lengths, offsets):
    from sgl_kernel_npu.operators.mamba import ssd_state_passing_fwd

    impl, _ = get_test_impls()
    require_test_impl(ssd_state_passing_fwd, impl)
    labels = [request for request, length in enumerate(lengths) for _ in range(length)]
    initial = torch.arange(1, len(lengths) + 1, dtype=torch.float32).view(-1, 1, 1)
    chunks = (len(labels) + 3) // 4
    decay = torch.log(torch.tensor(0.5)) * torch.arange(1, 5).expand(1, 1, chunks, 4)
    tail = len(labels) % 4
    if tail:
        decay[:, :, -1, tail:] = decay[:, :, -1, tail - 1 : tail]
    states = torch.zeros((1, chunks, 1, 1))
    options = dict(
        initial_states=initial,
        seq_idx=torch.tensor([labels], dtype=torch.int32),
        is_cont_batched=True,
        chunk_offsets=torch.tensor(offsets, dtype=torch.int32),
        impl=impl,
    )
    entries, final = ssd_state_passing_fwd(states, decay, **options)
    state = initial[labels[0]].clone()
    expected_entries = []
    previous = labels[0]
    for token, label in enumerate(labels):
        if token % 4 == 0:
            expected_entries.append(state)
        if label != previous:
            state = initial[label]
        state = state * 0.5
        previous = label
    torch.testing.assert_close(
        entries.flatten(), torch.stack(expected_entries).flatten()
    )
    torch.testing.assert_close(final.flatten(), state.flatten())
    with pytest.raises(ValueError, match="nonempty packed input"):
        ssd_state_passing_fwd(
            states, decay, **dict(options, chunk_offsets=options["chunk_offsets"][:0])
        )


@pytest.mark.parametrize("warm", [False, True], ids=["cold", "warm"])
def test_state_passing_int64_request_ids(warm):
    from sgl_kernel_npu.operators.mamba import ssd_state_passing_fwd

    states = torch.tensor([[[[2.0]], [[3.0]]]])
    decay = torch.zeros(1, 1, 2, 4)
    labels = torch.tensor([[0, 0, 0, 0, 1, 1, 1]], dtype=torch.int64)
    options = {}
    if warm:
        options = dict(
            initial_states=torch.tensor([[[5.0]], [[11.0]]]),
            is_cont_batched=True,
            chunk_offsets=torch.tensor([0, 0], dtype=torch.int32),
        )
    impl, _ = get_test_impls()
    require_test_impl(ssd_state_passing_fwd, impl)
    entries, final = ssd_state_passing_fwd(
        states, decay, seq_idx=labels, impl=impl, **options
    )
    torch.testing.assert_close(
        entries.flatten(), torch.tensor([5.0, 7.0] if warm else [0.0, 2.0])
    )
    torch.testing.assert_close(final.flatten(), torch.tensor([14.0 if warm else 3.0]))


def test_cumsum_strided_inputs():
    from sgl_kernel_npu.operators.mamba import ssd_chunk_cumsum_fwd

    dt = torch.randn(2, 127, 10)[:, :, ::2]
    A = -torch.rand(10)[::2]
    bias = torch.randn(10)[::2]
    check_accuracy(ssd_chunk_cumsum_fwd, (dt, A, 96, bias, True), standard=FP32)


def test_preprocessing_empty_sequence():
    from sgl_kernel_npu.operators.mamba import (
        ssd_bmm_chunk_fwd,
        ssd_chunk_cumsum_fwd,
        ssd_state_passing_fwd,
    )

    impl, _ = get_test_impls()
    for op in (ssd_bmm_chunk_fwd, ssd_chunk_cumsum_fwd, ssd_state_passing_fwd):
        require_test_impl(op, impl)
    empty = torch.empty(1, 0, 2)
    decay, dt = ssd_chunk_cumsum_fwd(empty, torch.ones(2), 4, impl=impl)
    assert decay.shape == dt.shape == (1, 2, 0, 4)
    assert ssd_bmm_chunk_fwd(empty, empty, 4, impl=impl).shape == (1, 0, 4, 4)
    initial = torch.ones(1, 2, 3)
    entries, final = ssd_state_passing_fwd(
        torch.empty(1, 0, 2, 3), decay, initial, impl=impl
    )
    assert entries.shape == (1, 0, 2, 3)
    torch.testing.assert_close(final, initial)


@pytest.mark.parametrize("limit", [(1.0,), (2.0, 1.0), (float("nan"), 1.0)])
def test_cumsum_invalid_limits(limit):
    from sgl_kernel_npu.operators.mamba import ssd_chunk_cumsum_fwd

    with pytest.raises(ValueError, match="dt_limit"):
        ssd_chunk_cumsum_fwd(torch.zeros(1, 2, 1), torch.zeros(1), 2, dt_limit=limit)
