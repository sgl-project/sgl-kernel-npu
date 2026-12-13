import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.performance import check_performance

perf_shape = [(32, 4, 128)]


def generate_data(shape, mode):
    tokens, heads, dim = shape
    if heads == 4:
        # The Q view skips the K head at the end of each projected QK row.
        x = torch.randn((tokens, 5, dim), dtype=torch.bfloat16)[:, :heads]
    else:
        x = torch.randn(shape, dtype=torch.bfloat16)
    weight = torch.randn(dim, dtype=x.dtype)
    angles = torch.randn(tokens + 3, 32)
    cache = torch.cat((angles.cos(), angles.sin()), dim=-1)
    if mode == "text":
        return x, weight, cache[:tokens].to(x.dtype), 1e-6, [], 64
    # Different coordinates on each axis expose accidental use of text positions.
    positions = torch.arange(tokens)[None, :] + torch.arange(3)[:, None]
    if heads == 1:
        # The pooled key owns one [T, 3] coordinate matrix, transposed for RoPE.
        positions = positions.T.contiguous().T
    if mode in ("lookup", "lookup-negative"):
        if mode == "lookup-negative":
            positions[0, 0] = -1
            positions[2, 0] = -cache.shape[0]
        return x, weight, cache, 1e-6, [11, 11, 10], 64, positions
    return x, weight, cache[positions].to(x.dtype), 1e-6, [11, 11, 10], 64


@pytest.mark.parametrize(
    "shape,mode",
    [
        pytest.param((1, 1, 128), "text", id="qwen3-8-flash-next-text-key-h1-d128"),
        pytest.param(
            (32, 4, 128), "lookup", id="qwen3-8-flash-next-mm-query-t32-lookup"
        ),
        pytest.param(
            (8192, 4, 128), "gathered", id="qwen3-8-flash-next-prefill-q8192-h4"
        ),
        pytest.param(
            (2048, 1, 128), "gathered", id="qwen3-8-flash-next-prefill-pooled-k2048"
        ),
        pytest.param(
            (128, 1, 128), "lookup", id="qwen3-8-flash-next-verify-b32-w4-key"
        ),
        pytest.param((1, 1, 128), "lookup-negative", id="edge-negative-rope-indices"),
        pytest.param((0, 1, 128), "text", id="edge-no-token-rows"),
    ],
)
def test_normalize_and_rotate_indexer_heads(shape, mode):
    from sgl_kernel_npu.operators.norm import qsa_rmsnorm_mrope

    executor = check_accuracy(qsa_rmsnorm_mrope, args=generate_data(shape, mode))
    check_performance(executor, enable_perf=shape in perf_shape)


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "head_dim,expected",
    [
        pytest.param(128, True, id="qwen3-8-flash-next-indexer-d128-rope64"),
        pytest.param(256, False, id="edge-head-too-wide-d256-rope64"),
        pytest.param(32, False, id="edge-rope-wider-than-head-d32-rope64"),
    ],
)
def test_can_use_qsa_rmsnorm_mrope_head_dim(head_dim, expected):
    from sgl_kernel_npu.operators.norm import can_use_qsa_rmsnorm_mrope

    supported = can_use_qsa_rmsnorm_mrope(
        torch.bfloat16, torch.bfloat16, rope_dim=64, head_dim=head_dim
    )
    assert supported is expected


@pytest.mark.extra_checks
def test_require_unit_stride_for_norm_weight():
    from sgl_kernel_npu.operators.norm import qsa_rmsnorm_mrope

    x, weight, *rotary = generate_data((1, 1, 128), "text")
    strided_weight = weight.new_zeros(2 * weight.numel())[::2]
    with pytest.raises(ValueError, match="unit last stride"):
        qsa_rmsnorm_mrope(x, strided_weight, *rotary)


@pytest.mark.extra_checks
def test_reject_head_wider_than_128_with_valid_rope_width():
    from sgl_kernel_npu.operators.norm import qsa_rmsnorm_mrope

    args = generate_data((1, 1, 129), "text")
    with pytest.raises(ValueError, match="head dimensions up to 128"):
        qsa_rmsnorm_mrope(*args)
