import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.performance import check_performance

perf_shape = [(8, 129280)]


def generate_test_data(rows, vocab, dtype, precomputed_noise, full_bias=False):
    temperatures = torch.ones(rows, dtype=torch.float32)
    if rows > 1 and not full_bias:
        temperatures[::2] = 0
    return {
        "base_logits": torch.randn(rows, vocab, dtype=dtype),
        "bias": torch.randn(rows, vocab if full_bias else vocab - 3, dtype=dtype),
        "temperatures": temperatures,
        "key": 1,
        "offset": torch.zeros(1, dtype=torch.int64),
        "step": 0,
        "step_dtype": dtype,
        "exp_noise": (
            torch.rand(rows, vocab, dtype=torch.float32) + 0.1
            if precomputed_noise
            else None
        ),
    }


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "rows,vocab",
    [
        pytest.param(1, 513, id="single-partial-tile"),
        pytest.param(8, 4097, id="batched-cross-tile"),
    ],
)
@pytest.mark.parametrize(
    "precomputed_noise", [True, False], ids=["external-noise", "philox"]
)
def test_markov_sample(rows, vocab, dtype, precomputed_noise):
    from sgl_kernel_npu.operators.sample import markov_sample_step_triton

    kwargs = generate_test_data(rows, vocab, dtype, precomputed_noise)
    executor = check_accuracy(markov_sample_step_triton, kwargs=kwargs)
    check_performance(executor, enable_perf=False)


@pytest.mark.parametrize(
    "rows,vocab,dtype",
    [pytest.param(8, 129280, torch.bfloat16, id="deepseek-v4-flash-b8")],
)
def test_markov_sample_deepseek_v4_flash(rows, vocab, dtype):
    from sgl_kernel_npu.operators.sample import markov_sample_step_triton

    # Full model vocabulary, BF16 logits and batch 8 as an example workload.
    kwargs = generate_test_data(rows, vocab, dtype, False, full_bias=True)
    executor = check_accuracy(markov_sample_step_triton, kwargs=kwargs)
    check_performance(executor, enable_perf=(rows, vocab) in perf_shape)


def greedy_inputs(rows, width, dtype):
    return {
        "base_logits": torch.zeros(rows, 3, width, dtype=dtype)[:, 1],
        "bias": torch.zeros(rows, width, dtype=torch.float32),
        "temperatures": torch.zeros(rows, dtype=torch.float32),
        "key": 1,
        "offset": torch.zeros(1, dtype=torch.int64),
        "step": 0,
        "step_dtype": torch.float32,
        "has_sampled_rows": False,
    }


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_local_greedy_step(dtype):
    from sgl_kernel_npu.operators.sample import markov_sample_step_triton

    inputs = greedy_inputs(8, 129280, dtype)
    inputs["base_logits"][:, :2] = 1
    inputs["bias"][:, 1] = 2**-9
    executor = check_accuracy(markov_sample_step_triton, kwargs=inputs)
    check_performance(executor, enable_perf=False)
    assert markov_sample_step_triton(**inputs).tolist() == [1] * 8


def test_local_greedy_fallbacks():
    from sgl_kernel_npu.operators.sample import markov_sample_step_triton

    inputs = greedy_inputs(8, 16384, torch.bfloat16)
    inputs["base_logits"][:, :2] = 1
    inputs["bias"][:, 1] = 2**-9
    rounded = markov_sample_step_triton(**dict(inputs, step_dtype=torch.bfloat16))
    assert rounded.tolist() == [0] * 8
    inputs["base_logits"][:, -1] = 100
    padded = dict(inputs, bias=inputs["bias"][:, :-1])
    assert markov_sample_step_triton(**padded).tolist() == [1] * 8
    gathered = []

    def gather(partials):
        gathered.append(partials)
        return partials

    sharded = markov_sample_step_triton(**padded, gather=gather, vocab_start=4)
    assert len(gathered) == 1
    assert sharded.tolist() == [5] * 8
    saved = torch.empty_like(inputs["bias"])
    local = markov_sample_step_triton(**inputs, logits_out=saved)
    assert local.tolist() == [16383] * 8
    assert torch.equal(saved, inputs["base_logits"].float() + inputs["bias"])


@pytest.mark.extra_checks
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_greedy_tile_boundaries_on_replay(dtype):
    from sgl_kernel_npu.operators.sample import markov_sample_step_triton

    inputs = greedy_inputs(8, 16385, dtype)
    for warmup in range(3):
        markov_sample_step_triton(**inputs)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        tokens = markov_sample_step_triton(**inputs)
    for step in range(5):
        base = torch.zeros((8, 16385), dtype=dtype, device="cpu")
        bias = torch.zeros_like(base, dtype=torch.float32)
        base[:, step] = 1
        bias[:, -1] = 1
        bias[0, -1] += 2**-9
        bias[1, 4095] = bias[1, 4096] = torch.nan
        bias[2, 8192] = bias[2, -1] = torch.inf
        bias[3, :] = -torch.inf
        inputs["base_logits"].copy_(base)
        inputs["bias"].copy_(bias)
        graph.replay()
        torch.npu.synchronize()
        expected = (base.float() + bias).argmax(dim=-1)
        torch.testing.assert_close(tokens.cpu(), expected, rtol=0, atol=0)
