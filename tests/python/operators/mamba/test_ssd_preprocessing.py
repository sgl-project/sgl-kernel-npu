import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.common import (
    get_skip_acc_check,
    get_test_impls,
    require_distinct_impls,
    require_test_impl,
)
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

# Nemotron-3 Nano 4B TP1 prefill (H=96, G=8, P=80, D=128) with a 3-token tail in K=256 chunks.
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


@pytest.mark.parametrize(
    "shape",
    [
        pytest.param(PERF_CUMSUM, id="nano_tp1_tail"),
        # Multi-batch, odd head count, non-power-of-two chunk (96) with partial tail.
        pytest.param(
            (2, 107, 7, 96), id="batched_nonpow2_chunk", marks=pytest.mark.extra_checks
        ),
        # Degenerate single-token, single-head, single-element chunk.
        pytest.param((1, 1, 1, 1), id="minimal_1token", marks=pytest.mark.extra_checks),
    ],
)
@pytest.mark.parametrize(
    "mode",
    [pytest.param("defaults", marks=pytest.mark.extra_checks), "softplus", "clipped"],
)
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


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "late_step",
    [1e10, pytest.param(float("inf"), marks=pytest.mark.extra_checks)],
    ids=["large", "infinite"],
)
def test_ssd_cumsum_late_step_preserves_prefix(late_step):
    if get_skip_acc_check():
        pytest.skip("accuracy checks disabled")
    from sgl_kernel_npu.operators.mamba import ssd_chunk_cumsum_fwd

    steps = torch.ones((1, 128, 3), dtype=torch.float32)
    steps[0, 63] = late_step
    A = -torch.ones(3, dtype=torch.float32)
    impl, _ = get_test_impls()
    require_test_impl(ssd_chunk_cumsum_fwd, impl)
    decay, _ = ssd_chunk_cumsum_fwd(steps, A, 128, impl=impl)
    expected = (-steps.cpu().transpose(1, 2)).cumsum(-1).unsqueeze(2)
    torch.testing.assert_close(decay.cpu(), expected, atol=0, rtol=1e-6)


@pytest.mark.extra_checks
def test_ssd_chunk_cumsum_chunk_size_limits():
    from sgl_kernel_npu.operators.mamba import ssd_chunk_cumsum_fwd

    impl, impl_ref = get_test_impls()
    require_test_impl(ssd_chunk_cumsum_fwd, impl)
    dt = torch.ones(1, 1, 1)
    A = -torch.ones(1)
    for choice in (impl, impl_ref):
        with pytest.raises(ValueError, match="positive"):
            ssd_chunk_cumsum_fwd(dt, A, 0, impl=choice)
    if impl in ("auto", "triton"):
        for size in (513, 65536):
            with pytest.raises(ValueError, match="512"):
                ssd_chunk_cumsum_fwd(dt, A, size, impl=impl)
    for choice in (impl, impl_ref):
        if choice == "torch_native":
            decay, _ = ssd_chunk_cumsum_fwd(dt, A, 513, impl=choice)
            assert decay.shape == (1, 1, 1, 513)
            break


@pytest.mark.extra_checks
def test_state_passing_rejects_invalid_metadata():
    from sgl_kernel_npu.operators.mamba import ssd_state_passing_fwd

    states = torch.zeros(1, 2, 1, 4)
    decay = torch.zeros(1, 1, 2, 4)
    for labels in (
        torch.empty(8, dtype=torch.int32),
        torch.empty(2, 8, dtype=torch.int32),
        torch.empty(1, 0, dtype=torch.int32),
        torch.empty(1, 4, dtype=torch.int32),
        torch.empty(1, 8, dtype=torch.float32),
        torch.empty(1, 8, dtype=torch.bool),
        torch.empty(1, 8, dtype=torch.int32, device="meta"),
    ):
        with pytest.raises(ValueError, match="seq_idx"):
            ssd_state_passing_fwd(states, decay, seq_idx=labels)
    with pytest.raises(ValueError, match="initial_states"):
        ssd_state_passing_fwd(
            states[:, :0],
            decay[:, :, :0],
            initial_states=torch.empty(0, 1, 4),
            seq_idx=torch.empty(1, 0, dtype=torch.int32),
            is_cont_batched=True,
        )


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "dt_dtype",
    [pytest.param(torch.float32, marks=pytest.mark.extra_checks), torch.bfloat16],
)
def test_ssd_chunk_cumsum_max_chunk_size(dt_dtype):
    if get_skip_acc_check():
        pytest.skip("accuracy checks disabled")
    from sgl_kernel_npu.operators.mamba import ssd_chunk_cumsum_fwd

    impl, impl_ref = get_test_impls()
    require_distinct_impls(ssd_chunk_cumsum_fwd, impl, impl_ref)
    dt = torch.ones((1, 513, 8), dtype=dt_dtype, device="npu")
    A = -torch.full((8,), 0.125, dtype=torch.float32, device="npu")
    bias = torch.full((8,), 0.25, dtype=torch.float32, device="npu")
    options = {"dt_bias": bias, "dt_softplus": True}
    actual = ssd_chunk_cumsum_fwd(dt, A, 512, impl=impl, **options)
    expected = ssd_chunk_cumsum_fwd(dt, A, 512, impl=impl_ref, **options)
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, rtol=2e-4, atol=2e-5)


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


@pytest.mark.parametrize(
    "shape",
    [
        pytest.param(PERF_BMM, id="nano_tp1_grouped_tail"),
        # Multi-batch 3-D ungrouped layout with non-power-of-two width (36) and chunk (96).
        pytest.param(
            (2, 143, 0, 36, 96),
            id="batched_ungrouped_nonpow2",
            marks=pytest.mark.extra_checks,
        ),
        # Grouped layout with strided a/b views (triggered when L==67) and a 3-token tail.
        pytest.param(
            (1, 67, 2, 32, 64),
            id="strided_grouped_tail",
            marks=pytest.mark.extra_checks,
        ),
    ],
)
@pytest.mark.parametrize(
    "mode",
    [
        pytest.param("default", marks=pytest.mark.extra_checks),
        "masked",
        pytest.param("causal", marks=pytest.mark.extra_checks),
        "masked_causal",
    ],
)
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


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "a_dtype,b_dtype",
    [
        pytest.param(torch.float32, torch.float32, marks=pytest.mark.extra_checks),
        pytest.param(torch.float16, torch.float16, marks=pytest.mark.extra_checks),
        pytest.param(torch.float32, torch.bfloat16, marks=pytest.mark.extra_checks),
        (torch.float16, torch.bfloat16),
    ],
)
def test_ssd_bmm_dot_dtype(a_dtype, b_dtype):
    if get_skip_acc_check():
        pytest.skip("accuracy checks disabled")
    from sgl_kernel_npu.operators.mamba import ssd_bmm_chunk_fwd

    if (a_dtype, b_dtype) == (torch.float16, torch.bfloat16):
        # FP16 preserves this increment, while conversion to BF16 rounds it to 1.
        a = torch.zeros((1, 1, 32), dtype=a_dtype, device="npu")
        b = torch.zeros((1, 1, 32), dtype=b_dtype, device="npu")
        a[0, 0, 0] = 1 + 2**-9
        b[0, 0, 0] = 1
        for impl in get_test_impls():
            require_test_impl(ssd_bmm_chunk_fwd, impl)
            result = ssd_bmm_chunk_fwd(a, b, 64, output_dtype=torch.float32, impl=impl)
            torch.testing.assert_close(
                result[0, 0, 0, 0].cpu(),
                torch.tensor(1.0, device="cpu"),
                rtol=0,
                atol=0,
            )
    else:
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
        pytest.param(
            PERF_PASSING, "zero", id="nano_tp1_zero", marks=pytest.mark.extra_checks
        ),
        pytest.param(PERF_PASSING, "dense_warm", id="nano_tp1_dense_warm"),
        # Multi-batch, non-power-of-two state dim (37) with a partial tail chunk.
        pytest.param(
            (2, 141, 2, 37, 128),
            "zero",
            id="batched_odd_dim_zero",
            marks=pytest.mark.extra_checks,
        ),
        pytest.param(
            (2, 141, 2, 37, 128),
            "dense_warm",
            id="batched_odd_dim_dense_warm",
            marks=pytest.mark.extra_checks,
        ),
        # Three packed requests crossing chunk boundaries with non-power-of-two state dim (37).
        pytest.param(
            (1, 269, 3, 37, 128),
            "packed_cold",
            id="packed_multi_req_cold",
            marks=pytest.mark.extra_checks,
        ),
        pytest.param((1, 269, 3, 37, 128), "packed_warm", id="packed_multi_req_warm"),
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


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "lengths, offsets",
    [
        pytest.param([1, 0, 7], [0, 1, 0], marks=pytest.mark.extra_checks),
        pytest.param([1, 0, 7], [0, 1, 1, 0], marks=pytest.mark.extra_checks),
        pytest.param([0, 7], [0, 0], marks=pytest.mark.extra_checks),
        pytest.param([4, 0, 3, 0], [0, 0], marks=pytest.mark.extra_checks),
        ([1, 0, 0, 7], [0, 1, 0]),
    ],
)
def test_ssd_packed_state_passing_empty_requests(lengths, offsets):
    if get_skip_acc_check():
        pytest.skip("accuracy checks disabled")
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
    entries_no_offsets, final_no_offsets = ssd_state_passing_fwd(
        states, decay, **dict(options, chunk_offsets=None)
    )
    torch.testing.assert_close(entries_no_offsets, entries)
    torch.testing.assert_close(final_no_offsets, final)


@pytest.mark.extra_checks
@pytest.mark.parametrize("warm", [False, True], ids=["cold", "warm"])
def test_state_passing_int64_request_ids(warm):
    if get_skip_acc_check():
        pytest.skip("accuracy checks disabled")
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


@pytest.mark.extra_checks
def test_cumsum_strided_inputs():
    if get_skip_acc_check():
        pytest.skip("accuracy checks disabled")
    from sgl_kernel_npu.operators.mamba import ssd_chunk_cumsum_fwd

    dt = torch.randn(2, 127, 10)[:, :, ::2]
    A = -torch.rand(10)[::2]
    bias = torch.randn(10)[::2]
    check_accuracy(ssd_chunk_cumsum_fwd, (dt, A, 96, bias, True), standard=FP32)


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "mode",
    [
        pytest.param("cold", marks=pytest.mark.extra_checks),
        pytest.param("dense_warm", marks=pytest.mark.extra_checks),
        "packed_warm",
    ],
)
def test_state_passing_zero_chunks(mode):
    if get_skip_acc_check():
        pytest.skip("accuracy checks disabled")
    from sgl_kernel_npu.operators.mamba import ssd_state_passing_fwd

    impl, _ = get_test_impls()
    require_test_impl(ssd_state_passing_fwd, impl)
    states = torch.empty(1, 0, 2, 4, device="npu")
    decay = torch.empty(1, 2, 0, 128, device="npu")
    initial = None if mode == "cold" else torch.randn(1, 2, 4, device="npu")
    packed = mode == "packed_warm"
    seq_idx = torch.empty(1, 0, dtype=torch.int32, device="npu") if packed else None
    entry, final = ssd_state_passing_fwd(
        states,
        decay,
        initial_states=initial,
        seq_idx=seq_idx,
        is_cont_batched=packed,
        impl=impl,
    )
    assert entry.shape == states.shape
    assert final.shape == (1, 2, 4)
    assert final.dtype == torch.float32
    torch.testing.assert_close(
        final, torch.zeros_like(final) if initial is None else initial
    )


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "labels",
    [
        torch.zeros(1, 3, dtype=torch.int32),
        torch.zeros(1, 4, dtype=torch.float32),
        torch.zeros(1, 4, dtype=torch.bool),
        torch.zeros(1, 4, dtype=torch.complex64),
        torch.empty(1, 4, dtype=torch.int32, device="meta"),
    ],
)
def test_bmm_rejects_invalid_labels(labels):
    from sgl_kernel_npu.operators.mamba import ssd_bmm_chunk_fwd

    a = torch.zeros(1, 4, 8)
    with pytest.raises(ValueError, match="seq_idx"):
        ssd_bmm_chunk_fwd(a, a, 4, seq_idx=labels)


@pytest.mark.extra_checks
@pytest.mark.parametrize("chunk_size", [None, 0])
def test_state_passing_rejects_empty_decay_width(chunk_size):
    from sgl_kernel_npu.operators.mamba import ssd_state_passing_fwd

    states = torch.zeros(1, 2, 1, 4)
    decay = torch.zeros(1, 1, 2, 0)
    with pytest.raises(ValueError, match="chunk_size must be positive"):
        ssd_state_passing_fwd(states, decay, chunk_size=chunk_size)


@pytest.mark.extra_checks
@pytest.mark.parametrize("dtype", [torch.uint8, torch.int8, torch.int16])
def test_bmm_narrow_integer_labels(dtype):
    if get_skip_acc_check():
        pytest.skip("accuracy checks disabled")
    from sgl_kernel_npu.operators.mamba import ssd_bmm_chunk_fwd

    a = torch.randn(1, 4, 32, device="npu", dtype=torch.float16)
    labels = torch.tensor([[0, 0, 1, 1]], device="npu", dtype=dtype)
    impl, impl_ref = get_test_impls()
    require_distinct_impls(ssd_bmm_chunk_fwd, impl, impl_ref)
    actual = ssd_bmm_chunk_fwd(a, a, 4, seq_idx=labels, impl=impl)
    expected = ssd_bmm_chunk_fwd(a, a, 4, seq_idx=labels, impl=impl_ref)
    torch.testing.assert_close(actual, expected, atol=0.1, rtol=0.01)


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "dtype,high", [(torch.uint16, 2**15), (torch.uint32, 2**31), (torch.uint64, 2**63)]
)
def test_bmm_wide_unsigned_labels(dtype, high):
    if get_skip_acc_check():
        pytest.skip("accuracy checks disabled")
    from sgl_kernel_npu.operators.mamba import ssd_bmm_chunk_fwd

    impl, _ = get_test_impls()
    require_test_impl(ssd_bmm_chunk_fwd, impl)
    values = [0, high + 1, high + 1, high * 2 - 1, 0]
    labels = torch.tensor([values], dtype=dtype, device="cpu").to("npu")
    a = torch.ones(1, 5, 32, dtype=torch.float16, device="npu")
    actual = ssd_bmm_chunk_fwd(
        a, a, 8, seq_idx=labels, output_dtype=torch.float32, impl=impl
    )
    expected = torch.tensor(
        [[32.0 if i == j else 0.0 for j in values] for i in values], device="cpu"
    )
    torch.testing.assert_close(actual[0, 0, :5, :5].cpu(), expected, rtol=0, atol=0)
    assert torch.count_nonzero(actual[0, 0, 5:, :]) == 0
    assert torch.count_nonzero(actual[0, 0, :, 5:]) == 0


@pytest.mark.extra_checks
def test_bmm_rejects_quantized_labels():
    from sgl_kernel_npu.operators.mamba import ssd_bmm_chunk_fwd

    a = torch.zeros(1, 4, 8, device="cpu")
    labels = torch.quantize_per_tensor(
        torch.zeros(1, 4, device="cpu"), 1.0, 0, torch.qint8
    )
    with pytest.raises(ValueError, match="integer dtype"):
        ssd_bmm_chunk_fwd(a, a, 4, seq_idx=labels)
