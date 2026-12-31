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


@pytest.mark.parametrize(
    "shape,mode",
    [
        ((8, 4, 128), "lookup"),
        ((32, 1, 128), "lookup-negative"),
        ((4096, 4, 128), "gathered"),
        ((1025, 1, 128), "gathered"),
        ((17, 1, 128), "text"),
        ((9, 1, 96), "text"),
        ((4, 1, 64), "text"),
        ((0, 4, 128), "text"),
    ],
)
def test_e4m3_matches_saturated_bf16(shape, mode):
    from sgl_kernel_npu.operators.norm import qsa_rmsnorm_mrope
    from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware

    if get_hardware().generation != Generation.ARCH35:
        pytest.skip("QSA E4M3 output requires arch35")
    args = generate_data(shape, mode)
    args[1][::5] = 1024
    ref = qsa_rmsnorm_mrope(*args)
    dtype = torch.float8_e4m3fn
    actual = qsa_rmsnorm_mrope(*args, output_dtype=dtype)
    assert ref.dtype == torch.bfloat16
    assert actual.dtype == dtype
    # Compare the encoding after the original BF16 rounding, including outliers.
    expected = ref.cpu().float().clamp(-448, 448).to(dtype)
    assert torch.equal(actual.view(torch.uint8).cpu(), expected.view(torch.uint8))


@pytest.mark.parametrize("mode", ["text", "lookup-negative", "gathered"])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_e4m3_direct_key_store(mode, index_dtype):
    from sgl_kernel_npu.operators.norm import qsa_rmsnorm_mrope
    from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware

    if get_hardware().generation != Generation.ARCH35:
        pytest.skip("QSA E4M3 output requires arch35")
    args = generate_data((8, 1, 128), mode)
    args[1][::5] = 1024
    dtype = torch.float8_e4m3fn
    device = args[0].device
    slots = torch.tensor(
        [4, -1, 0, 7, 2, 2**30, 6, -2], dtype=index_dtype, device=device
    )
    cache = torch.full((7, 1, 128), 0x5A, dtype=torch.uint8, device=device).view(dtype)
    expected = cache.view(torch.uint8).cpu().clone()
    dense = qsa_rmsnorm_mrope(*args, output_dtype=dtype).view(torch.uint8).cpu()
    for row, slot in enumerate(slots.cpu().tolist()):
        if 0 <= slot < expected.size(0):
            expected[slot] = dense[row]
    result = qsa_rmsnorm_mrope(
        *args, output_dtype=dtype, cache=cache, cache_slots=slots
    )
    assert result is cache
    assert torch.equal(cache.view(torch.uint8).cpu(), expected)


def test_e4m3_output_mode():
    from sgl_kernel_npu.operators.norm import qsa_rmsnorm_mrope
    from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware

    # Unit RMS and an identity rotation isolate the cast on both sides of R.
    x = torch.ones((32, 4, 128), dtype=torch.bfloat16)
    weight = x.new_full((128,), 1024)
    weight[1::2] = -1024
    cache = x.new_zeros((32, 64))
    cache[:, :32] = 1
    args = (x, weight, cache, 1e-6, [], 64)
    kwargs = {"output_dtype": torch.float8_e4m3fn}
    if get_hardware().generation != Generation.ARCH35:
        with pytest.raises(ValueError, match="arch35"):
            qsa_rmsnorm_mrope(*args, **kwargs)
        return
    executor = check_accuracy(
        qsa_rmsnorm_mrope,
        args=args,
        kwargs=kwargs,
        result_transform=lambda out: out.view(torch.uint8).cpu(),
    )
    check_performance(executor, enable_perf=tuple(x.shape) in perf_shape)


@pytest.mark.extra_checks
def test_reject_unsupported_output_dtype():
    from sgl_kernel_npu.operators.norm import qsa_rmsnorm_mrope

    args = generate_data((1, 1, 128), "text")
    with pytest.raises(ValueError, match="output_dtype"):
        qsa_rmsnorm_mrope(*args, output_dtype=torch.float16)
