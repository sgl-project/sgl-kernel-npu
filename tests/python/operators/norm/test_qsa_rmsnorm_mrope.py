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


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "shape,mode,rope_dim,cache_bf16,pos_dtype,eps,zero_sections,transposed_cs",
    [
        pytest.param(
            (17, 4, 96),
            "lookup",
            64,
            False,
            torch.int64,
            1e-6,
            False,
            False,
            id="non-pow2-dim-96-lookup",
        ),
        pytest.param(
            (33, 3, 100),
            "gathered",
            64,
            True,
            torch.int64,
            1e-6,
            False,
            False,
            id="non-pow2-h3-dim100",
        ),
        pytest.param(
            (64, 4, 64),
            "lookup",
            64,
            False,
            torch.int32,
            1e-6,
            False,
            False,
            id="no-tail-d64-r64-int32pos",
        ),
        pytest.param(
            (64, 4, 128),
            "lookup",
            128,
            False,
            torch.int64,
            1e-6,
            False,
            False,
            id="no-tail-d128-r128",
        ),
        pytest.param(
            (64, 4, 128),
            "lookup",
            32,
            True,
            torch.int64,
            1e-6,
            False,
            False,
            id="bf16-cache-r32",
        ),
        pytest.param(
            (64, 1, 65),
            "lookup",
            64,
            False,
            torch.int32,
            0,
            True,
            False,
            id="tail-dim-1-int-eps0-zero-sections",
        ),
        pytest.param(
            (256, 4, 128),
            "text",
            2,
            True,
            torch.int64,
            1e-6,
            False,
            False,
            id="min-rope-dim-2-tiled",
        ),
        pytest.param(
            (16, 1, 128),
            "lookup",
            2,
            False,
            torch.int64,
            1e-6,
            False,
            False,
            id="min-rope-dim-2-token-single-head",
        ),
        pytest.param(
            (64, 20, 128),
            "lookup",
            64,
            False,
            torch.int64,
            1e-6,
            False,
            False,
            id="multi-head-block-h20",
        ),
        pytest.param(
            (4096, 4, 128),
            "gathered",
            128,
            False,
            torch.int64,
            1e-6,
            False,
            False,
            id="tiled-ub-worst-r128-fp32cs",
        ),
        pytest.param(
            (4096, 4, 128),
            "gathered",
            128,
            True,
            torch.int64,
            1e-6,
            False,
            True,
            id="tiled-ub-r128-bf16cs-transposed",
        ),
        pytest.param(
            (4096, 4, 128),
            "gathered",
            32,
            False,
            torch.int64,
            1e-6,
            False,
            False,
            id="tiled-ub-worst-tail128-fp32cs",
        ),
        pytest.param(
            (4096, 4, 100),
            "gathered",
            64,
            True,
            torch.int64,
            1e-6,
            False,
            False,
            id="tiled-non-pow2-dim100",
        ),
        pytest.param(
            (4096, 2, 128),
            "text",
            64,
            False,
            torch.int64,
            1e-6,
            False,
            False,
            id="tiled-text-fp32cs",
        ),
        pytest.param(
            (4, 0, 128),
            "text",
            64,
            True,
            torch.int64,
            1e-6,
            False,
            False,
            id="edge-zero-heads",
        ),
        pytest.param(
            (70000, 1, 128),
            "gathered",
            64,
            True,
            torch.int64,
            1e-6,
            False,
            False,
            id="persistent-grid-over-65535",
        ),
    ],
)
def test_qsa_rmsnorm_mrope_generalization(
    shape, mode, rope_dim, cache_bf16, pos_dtype, eps, zero_sections, transposed_cs
):
    from sgl_kernel_npu.operators.norm import qsa_rmsnorm_mrope

    tokens, heads, dim = shape
    x = torch.randn(shape, dtype=torch.bfloat16)
    weight = torch.randn(dim, dtype=x.dtype)
    angles = torch.randn(tokens + 3, rope_dim // 2)
    cache = torch.cat((angles.cos(), angles.sin()), dim=-1)
    if cache_bf16:
        cache = cache.to(torch.bfloat16)
    if mode == "text":
        args = (x, weight, cache[:tokens], eps, [], rope_dim)
    else:
        positions = (torch.arange(tokens)[None, :] + torch.arange(3)[:, None]).to(
            pos_dtype
        )
        if zero_sections:
            sections = [0, 0, 0]
        else:
            sec_h = rope_dim // 6
            sec_w = rope_dim // 6
            sec_t = rope_dim // 2 - sec_h - sec_w
            sections = [sec_t, sec_h, sec_w]
        if mode == "lookup":
            args = (x, weight, cache, eps, sections, rope_dim, positions)
        else:
            gathered = cache[positions.long()]
            if transposed_cs:
                gathered = gathered.transpose(0, 1).contiguous().transpose(0, 1)
            args = (x, weight, gathered, eps, sections, rope_dim)
    check_accuracy(qsa_rmsnorm_mrope, args=args)
