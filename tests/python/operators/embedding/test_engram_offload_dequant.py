import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.performance import check_performance

# DeepSeek V4.1 gathers eight rows per token with 256 bytes per row.
perf_shape = [(1024, 8, 256)]


def generate_data(tokens, cols, dim):
    ids = (torch.arange(tokens * 3 * cols, dtype=torch.int64) % 1026 - 1).reshape(
        tokens, 3, cols
    )[:, 0, :]
    codes = (torch.arange(tokens * cols * dim, dtype=torch.int32) % 256).to(torch.uint8)
    codes = torch.where((codes & 127) == 127, 0, codes)
    scales = (
        (torch.arange(1024 * (dim // 32), dtype=torch.int32) % 35 + 110)
        .to(torch.uint8)
        .reshape(1024, -1)
    )
    scales[0].zero_()
    return dict(
        staging=codes,
        scale=scales,
        ids=ids,
        num_embed=1024,
        out=torch.full((tokens, cols, dim), -1, dtype=torch.bfloat16),
    )


@pytest.mark.parametrize(
    "tokens,cols,dim",
    [(0, 8, 32), (1, 8, 32), (17, 8, 128), (1024, 8, 256), (3, 8, 512)],
)
def test_engram_offload_dequant(tokens, cols, dim):
    from sgl_kernel_npu.operators.embedding import engram_offload_dequant

    kwargs = generate_data(tokens, cols, dim)
    executor = check_accuracy(
        engram_offload_dequant, kwargs=kwargs, mutable_kwargs=("out",)
    )
    check_performance(executor, enable_perf=(tokens, cols, dim) in perf_shape)


@pytest.mark.extra_checks
def test_noncontiguous_output():
    from sgl_kernel_npu.operators.embedding import engram_offload_dequant

    kwargs = generate_data(2, 8, 256)
    kwargs["out"] = torch.empty((2, 16, 256), dtype=torch.bfloat16)[:, ::2]
    with pytest.raises(ValueError, match="contiguous"):
        engram_offload_dequant(**kwargs)
