import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.common import require_test_impl
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

# DeepSeek V4.1 gathers eight rows per token with 256 bytes per row.
perf_shape = [(1024, 8, 256)]


def generate_data(tokens, cols, dim, seed=42):
    ids = (torch.arange(tokens * 3 * cols, dtype=torch.int64) % 1026 - 1).reshape(
        tokens, 3, cols
    )[:, 0, :]
    # A byte ramp repeats every 256 columns and hides wrong-row loads.
    rng = torch.Generator(device="cpu").manual_seed(seed)
    codes = torch.randint(
        0, 256, (tokens * cols * dim,), generator=rng, device="cpu", dtype=torch.uint8
    )
    codes = torch.where((codes & 127) == 127, 0, codes)
    scales = torch.randint(
        110, 145, (1024, dim // 32), generator=rng, device="cpu", dtype=torch.uint8
    )
    return dict(
        staging=codes.to(ids.device),
        scale=scales.to(ids.device),
        ids=ids,
        num_embed=1024,
        out=torch.full((tokens, cols, dim), -1, dtype=torch.bfloat16),
    )


# Keep the production shape and an unaligned token tail in smoke tests.
@pytest.mark.parametrize(
    "tokens,cols,dim",
    [
        pytest.param(0, 8, 32, id="empty", marks=pytest.mark.extra_checks),
        pytest.param(1, 8, 32, id="single-token", marks=pytest.mark.extra_checks),
        pytest.param(17, 8, 128, id="unaligned-tail"),
        pytest.param(1024, 8, 256, id="deepseek-v4.1-production"),
        pytest.param(3, 8, 512, id="wide-vector", marks=pytest.mark.extra_checks),
        pytest.param(5, 3, 2048, id="wide-odd-columns", marks=pytest.mark.extra_checks),
    ],
)
def test_engram_offload_dequant(tokens, cols, dim):
    from sgl_kernel_npu.operators.embedding import engram_offload_dequant

    kwargs = generate_data(tokens, cols, dim)
    executor = check_accuracy(
        engram_offload_dequant,
        kwargs=kwargs,
        mutable_kwargs=("out",),
        standard={"torch.bfloat16": AccuracyStandard(atol=0, rtol=0)},
    )
    check_performance(executor, enable_perf=(tokens, cols, dim) in perf_shape)


def test_e8m0_boundaries_and_invalid_ids(impl_pair):
    from sgl_kernel_npu.operators.embedding import engram_offload_dequant

    impl, _ = impl_pair
    require_test_impl(engram_offload_dequant, impl)
    # Four groups in one row: E4M3FN 2, 1, -1 and 0.5. All products are
    # normal BF16 numbers, including the one with a subnormal FP32 scale.
    codes = torch.tensor([0x40, 0x38, 0xB8, 0x30], dtype=torch.uint8)
    staging = codes.repeat_interleave(32).repeat(3)
    scale = torch.tensor([[0, 1, 127, 254]], dtype=torch.uint8)
    ids = torch.tensor([[-1, 0, 1]], dtype=torch.int64)
    out = torch.full((1, 3, 128), -1, dtype=torch.bfloat16)
    engram_offload_dequant(staging, scale, ids, out, num_embed=1, impl=impl)
    expected = torch.zeros_like(out, device="cpu")
    expected[0, 1] = torch.tensor(
        [2.0**-126, 2.0**-126, -1.0, 2.0**126], dtype=torch.bfloat16, device="cpu"
    ).repeat_interleave(32)
    torch.testing.assert_close(out.cpu(), expected, atol=0, rtol=0)


@pytest.mark.extra_checks
def test_dequant_graph_replay(impl_pair):
    from sgl_kernel_npu.operators.embedding import engram_offload_dequant

    impl, _ = impl_pair
    require_test_impl(engram_offload_dequant, impl)
    if impl == "torch_native":
        pytest.skip("The CPU reference cannot be captured")
    kwargs = generate_data(17, 8, 256)
    engram_offload_dequant(**kwargs, impl=impl)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        engram_offload_dequant(**kwargs, impl=impl)
    for seed in (7, 31):
        ref = generate_data(17, 8, 256, seed=seed)
        ref["ids"].add_(seed)
        for name in ("staging", "scale", "ids"):
            kwargs[name].copy_(ref[name])
        graph.replay()
        torch.npu.synchronize()
        engram_offload_dequant(**ref, impl="torch_native")
        torch.testing.assert_close(kwargs["out"], ref["out"], atol=0, rtol=0)


@pytest.mark.extra_checks
def test_noncontiguous_output():
    from sgl_kernel_npu.operators.embedding import engram_offload_dequant

    kwargs = generate_data(2, 8, 256)
    kwargs["out"] = torch.empty((2, 16, 256), dtype=torch.bfloat16)[:, ::2]
    with pytest.raises(ValueError, match="contiguous"):
        engram_offload_dequant(**kwargs)


@pytest.mark.extra_checks
@pytest.mark.parametrize("name", ["staging", "scale"])
def test_truncated_input(name):
    from sgl_kernel_npu.operators.embedding import engram_offload_dequant

    kwargs = generate_data(2, 8, 256)
    kwargs[name] = kwargs[name][:-1]
    with pytest.raises(ValueError, match=name):
        engram_offload_dequant(**kwargs)
