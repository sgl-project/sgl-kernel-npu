import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import check_accuracy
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
    decay, transformed = ssd_chunk_cumsum_fwd(dt, A, 4, dt_softplus=True)
    expected = torch.nn.functional.softplus(dt.cpu()).reshape(1, 1, 1, 4)
    torch.testing.assert_close(transformed.cpu(), expected, atol=0, rtol=1e-5)
    torch.testing.assert_close(decay.cpu(), -expected.cumsum(-1), atol=0, rtol=1e-5)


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
        kwargs = {}
    else:
        # The original kernel API accepts the output dtype as position five.
        args = (a, b, shape[-1], seq_idx, torch.float32)
        kwargs = {"causal": causal}
    executor = check_accuracy(
        ssd_bmm_chunk_fwd,
        args,
        kwargs=kwargs,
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
            # A stride-two view with poison values between the logical offsets.
            kwargs["chunk_offsets"] = torch.tensor([0, 99, 0, 99, 0, 99, 5, 99])[::2]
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
