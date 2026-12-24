"""Pixel and BF16 boundaries in the DeepSeek V4.1 image encoder on Ascend 910C and 950."""

import math

import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.common import require_test_impl
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

# The 2400 x 1700 and 574 x 424 images in SGLang #59860.
# The first TP4 rank owns 2,148 queries of the larger grid.
_SMALL = 34 * 46
_FULL = 78 * 110
_LOCAL = 2148
_WIDTH = 1024
_MLP_WIDTH = 2816
_EXACT = {
    "torch.bfloat16": AccuracyStandard(atol=0.0, rtol=0.0),
    "torch.float32": AccuracyStandard(atol=0.0, rtol=0.0),
}
perf_shape = {
    "qkv": [(_SMALL, _WIDTH), (_SMALL, _WIDTH // 4), (_FULL, _WIDTH)],
    "kv": [(_FULL - _LOCAL, _WIDTH)],
    "mlp": [(_FULL, _MLP_WIDTH)],
    "norm": [(_SMALL, _WIDTH), (_FULL, _WIDTH)],
}


def generate_data(tokens, width):
    torch.npu.manual_seed(42)
    return torch.randn(tokens, width, dtype=torch.bfloat16)


def _compare(operator, args, out, profile):
    executor = check_accuracy(
        operator,
        args=args,
        kwargs={"out": out},
        mutable_kwargs=("out",),
        standard=_EXACT,
    )
    check_performance(executor, enable_perf=profile)


@pytest.mark.parametrize(
    "tokens, heads, dim, parts, expanded",
    [
        (1, 1, 64, 2, False),
        (7, 8, 64, 3, True),
        (67, 16, 64, 2, True),
        # Head-parallel replay keeps the sequence and partitions 16 heads.
        (_SMALL, 2, 64, 3, False),
        (_SMALL, 4, 64, 3, False),
        (_SMALL, 16, 64, 3, False),
        (_LOCAL, 16, 64, 3, False),
        (_FULL, 16, 64, 3, False),
        (_FULL - _LOCAL, 16, 64, 2, False),
    ],
)
def test_split_qkv_rope(tokens, heads, dim, parts, expanded):
    from sgl_kernel_npu.operators.multimodal import split_qkv_rope

    width = heads * dim
    projection = generate_data(tokens, parts * width)
    angle = torch.randn(tokens, dim // 2, dtype=torch.float32)
    if expanded:
        # The second half is ignored, even if it differs from the first.
        angle = torch.cat((angle, torch.zeros_like(angle)), dim=-1)
    # KV slices can start inside a shared, sequence-sized destination.
    out = tuple(projection.new_empty(tokens + 1, heads, dim)[1:] for _ in range(parts))
    mode = "kv" if parts == 2 else "qkv"
    _compare(
        split_qkv_rope,
        (projection, angle.cos(), angle.sin()),
        out,
        (tokens, width) in perf_shape[mode],
    )


@pytest.mark.parametrize(
    "shape", [(1, 1), (137, 1056), (_LOCAL, _MLP_WIDTH), (_FULL, _MLP_WIDTH)]
)
def test_packed_silu_mul(shape):
    from sgl_kernel_npu.operators.multimodal import packed_silu_mul

    tokens, width = shape
    x = generate_data(tokens, 2 * width)
    executor = check_accuracy(packed_silu_mul, args=(x,), standard=_EXACT)
    check_performance(executor, enable_perf=shape in perf_shape["mlp"])


def test_silu_into_projection_grid():
    from sgl_kernel_npu.operators.multimodal import packed_silu_mul

    require_test_impl(packed_silu_mul, "auto")
    # A rank owns a contiguous interval. Test the tail of both tile axes
    # and ensure the kernel leaves adjacent ranks' rows untouched.
    rows, width = 67, 288
    x = generate_data(rows, 2 * width)
    grid = x.new_zeros(rows + 2, width)
    local = grid[1:-1]
    _compare(packed_silu_mul, (x,), local, False)
    for impl in ("torch_native", "auto"):
        grid.zero_()
        result = packed_silu_mul(x, out=local, impl=impl)
        assert result is local
        torch.testing.assert_close(local, packed_silu_mul(x), rtol=0, atol=0)
        assert not grid[0].any() and not grid[-1].any()


def test_silu_rounds_before_multiply():
    from sgl_kernel_npu.operators.multimodal import packed_silu_mul

    require_test_impl(packed_silu_mul, "auto")
    # This pair distinguishes BF16 SiLU from a single final BF16 cast.
    x = torch.tensor([[-2.0, 5.0]], dtype=torch.bfloat16)
    gate, up = x.chunk(2, dim=-1)
    expected = torch.nn.functional.silu(gate) * up
    late_cast = (torch.nn.functional.silu(gate.float()) * up).to(x.dtype)
    assert not torch.equal(expected, late_cast)
    torch.testing.assert_close(packed_silu_mul(x), expected, atol=0, rtol=0)


@pytest.mark.parametrize(
    "shape",
    [
        (1, 64),
        (7, 512),
        (513, _WIDTH),
        (_SMALL, _WIDTH),
        (_LOCAL, _WIDTH),
        (_FULL, _WIDTH),
    ],
)
def test_add_residual_square(shape):
    from sgl_kernel_npu.operators.multimodal import add_residual_square

    x = generate_data(*shape)
    branch = torch.randn_like(x)
    out = (torch.empty_like(x), torch.empty_like(x, dtype=torch.float32))
    _compare(add_residual_square, (x, branch), out, shape in perf_shape["norm"])


def test_residual_reuses_input():
    from sgl_kernel_npu.operators.multimodal import add_residual_square

    require_test_impl(add_residual_square, "auto")
    x = generate_data(17, _WIDTH)
    branch = torch.randn_like(x)
    squares = torch.empty_like(x, dtype=torch.float32)
    for _ in range(2):
        expected = x + branch
        add_residual_square(x, branch, out=(x, squares))
        torch.testing.assert_close(x, expected, atol=0, rtol=0)
        torch.testing.assert_close(squares, expected.float().square(), atol=0, rtol=0)


@pytest.mark.parametrize(
    "shape",
    [
        (1, 64),
        (9, 512),
        (769, _WIDTH),
        (_SMALL, _WIDTH),
        (_LOCAL, _WIDTH),
        (_FULL, _WIDTH),
    ],
)
@pytest.mark.parametrize("eps", [1e-6, 1e-5])
def test_rmsnorm_from_mean_square(shape, eps):
    from sgl_kernel_npu.operators.multimodal import rmsnorm_from_mean_square

    x = generate_data(*shape)
    means = x.float().square().mean(-1, keepdim=True)
    weight = torch.randn(shape[1], dtype=torch.float32)
    _compare(
        rmsnorm_from_mean_square,
        (x, means, weight, eps),
        torch.empty_like(x),
        shape in perf_shape["norm"] and eps == 1e-6,
    )


@pytest.mark.parametrize(
    "shape", [(1, 64), (513, 512), (_SMALL, _WIDTH), (_LOCAL, _WIDTH), (_FULL, _WIDTH)]
)
def test_add_rmsnorm(shape):
    from sgl_kernel_npu.operators.multimodal import add_rmsnorm

    x = generate_data(*shape)
    branch = torch.randn_like(x)
    weight = torch.randn(shape[1], dtype=torch.float32)
    out = (torch.empty_like(x), torch.empty_like(x))
    _compare(add_rmsnorm, (x, branch, weight, 1e-6), out, shape in perf_shape["norm"])


def test_add_rmsnorm_reuses_residual():
    from sgl_kernel_npu.operators.multimodal import add_rmsnorm

    require_test_impl(add_rmsnorm, "auto")
    # A wide dynamic range exposes changes in the FP32 reduction order.
    x = generate_data(_SMALL, _WIDTH)
    x *= (torch.randn_like(x, dtype=torch.float32) * 2.3).exp()
    branch = torch.randn_like(x) * 0.03
    weight = torch.randn(_WIDTH, dtype=torch.float32)
    expected = x.clone()
    out = (x, torch.empty_like(x))
    for _ in range(2):
        expected = expected + branch
        fp = expected.float()
        inv = torch.rsqrt(fp.square().mean(-1, keepdim=True) + 1e-5)
        add_rmsnorm(x, branch, weight, 1e-5, out=out)
        torch.testing.assert_close(out[0], expected, atol=0, rtol=0)
        torch.testing.assert_close(
            out[1], (fp * inv * weight).bfloat16(), atol=0, rtol=0
        )


def test_reciprocal_at_bf16_midpoint():
    from sgl_kernel_npu.operators.multimodal import rmsnorm_from_mean_square

    # The FP32 predecessor of four exposes the reciprocal correction when
    # the weight places the BF16 result on a rounding boundary.
    eps = 1e-6
    below_four = 4.0 - 2 * torch.finfo(torch.float32).eps
    means = torch.tensor([[below_four - eps], [0.0], [math.inf]], dtype=torch.float32)
    x = torch.ones(3, 64, dtype=torch.bfloat16)
    weight = torch.full(
        (64,), 1.0 + torch.finfo(torch.bfloat16).eps / 2, dtype=torch.float32
    )
    _compare(
        rmsnorm_from_mean_square, (x, means, weight, eps), torch.empty_like(x), False
    )


def test_invalid_layouts():
    from sgl_kernel_npu.operators.multimodal import (
        add_residual_square,
        packed_silu_mul,
        rmsnorm_from_mean_square,
        split_qkv_rope,
    )

    x = generate_data(7, 64)
    with pytest.raises(ValueError, match="even"):
        packed_silu_mul(generate_data(7, 65))
    with pytest.raises(ValueError, match="contiguous"):
        packed_silu_mul(x.T)
    with pytest.raises(ValueError, match="squares"):
        add_residual_square(x, x, out=(torch.empty_like(x), torch.empty_like(x)))
    with pytest.raises(ValueError, match="mean_square"):
        rmsnorm_from_mean_square(
            x, x.float(), x[0].float(), 1e-6, out=torch.empty_like(x)
        )
    # Even positive Python floats can underflow on conversion to FP32.
    means = x.float().square().mean(-1, keepdim=True)
    weight = x[0].float()
    for eps in (torch.finfo(torch.float32).tiny / 2, math.nan):
        with pytest.raises(ValueError, match="eps"):
            rmsnorm_from_mean_square(x, means, weight, eps, out=torch.empty_like(x))
    with pytest.raises(ValueError, match="projection"):
        split_qkv_rope(x, x.float(), x.float(), out=(x[:, None], x[:, None]))


@pytest.mark.parametrize("offset", [0, 1])
def test_changing_grid_and_alignment(offset):
    from sgl_kernel_npu.operators.multimodal import packed_silu_mul

    require_test_impl(packed_silu_mul, "auto")
    # Offset one BF16 element without changing shape or contiguity.
    for tokens in (1, 128, 131, 32):
        x = (
            generate_data(tokens + 1, 512)
            .flatten()[offset : offset + tokens * 512]
            .view(tokens, 512)
        )
        gate, up = x.chunk(2, dim=-1)
        torch.testing.assert_close(
            packed_silu_mul(x), torch.nn.functional.silu(gate) * up, atol=0, rtol=0
        )


def test_rotary_reuses_kernel_across_offsets():
    from sgl_kernel_npu.operators.multimodal import split_qkv_rope

    require_test_impl(split_qkv_rope, "auto")
    tokens, heads, dim = 17, 4, 64
    projection = generate_data(tokens, 3 * heads * dim)
    angles = torch.randn(tokens, dim // 2, dtype=torch.float32)
    cos, sin = angles.cos(), angles.sin()
    shape = (tokens, heads, dim)
    expected = tuple(projection.new_empty(shape) for _ in range(3))
    split_qkv_rope(projection, cos, sin, out=expected, impl="torch_native")

    # Change only the storage offset. A rotation must never write the guard
    # elements on either side of a contiguous destination.
    size = tokens * heads * dim
    storage = projection.new_empty(3, size + 2)
    for offset in (0, 1):
        storage.fill_(-1)
        out = tuple(row[offset : offset + size].view(shape) for row in storage)
        split_qkv_rope(projection, cos, sin, out=out)
        torch.testing.assert_close(out, expected, atol=0, rtol=0)
        assert (storage[:, -1] == -1).all()
        if offset:
            assert (storage[:, 0] == -1).all()


@pytest.mark.parametrize(
    "first, second, width",
    [
        (3 * 388, 4, 256),
        (8, 188, 128),
        (3 * _LOCAL, 4, 256),
        (_FULL, 2, 1024),
        (1, 1, 64),
    ],
)
def test_transpose_vision_groups(first, second, width):
    from sgl_kernel_npu.operators.multimodal import transpose_vision_groups

    require_test_impl(transpose_vision_groups, "auto")
    x = generate_data(first * second, width).view(first, second, width)
    _compare(transpose_vision_groups, (x,), x.new_empty(second, first, width), False)


def test_transpose_vision_groups_into_grid():
    from sgl_kernel_npu.operators.multimodal import transpose_vision_groups

    require_test_impl(transpose_vision_groups, "auto")
    # Context is restored directly into a rank's slice of the projection grid.
    for rows in (64, 65, 127):
        x = generate_data(4 * rows, 256).view(4, rows, 256)
        grid = x.new_zeros(rows + 2, 4, 256)
        transpose_vision_groups(x, out=grid[1:-1])
        torch.testing.assert_close(grid[1:-1], x.transpose(0, 1), atol=0, rtol=0)
        assert not grid[0].any() and not grid[-1].any()


@pytest.mark.parametrize("width", [1, 2048, 2049, 3 * 1540])
def test_resample_rows_u8(width):
    from sgl_kernel_npu.operators.multimodal import resample_rows_u8

    require_test_impl(resample_rows_u8, "auto")
    x = torch.randint(0, 256, (5, width), dtype=torch.uint8)
    indices = torch.tensor([[-1, 1, 2, 3], [1, 2, 3, 5]], dtype=torch.int32)
    weights = torch.tensor([[3, 1, -1, 0], [-1, 1, 3, 2]], dtype=torch.int32)
    executor = check_accuracy(
        resample_rows_u8,
        args=(x, indices, weights),
        kwargs={"precision_bits": 1},
        standard={"torch.uint8": AccuracyStandard(atol=0.0, rtol=0.0)},
    )
    check_performance(executor, enable_perf=False)


def test_resample_rounding_and_saturation():
    from sgl_kernel_npu.operators.multimodal import resample_rows_u8

    require_test_impl(resample_rows_u8, "auto")
    # One source pixel with unit value turns weights into test accumulators.
    bits = 22
    half = 1 << (bits - 1)
    weights = torch.tensor(
        [[-half * 3, half - 1, half, half + 1, 511 * half]], dtype=torch.int32
    )
    x = torch.ones((1, 1), dtype=torch.uint8)
    actual = resample_rows_u8(
        x, torch.zeros_like(weights), weights, precision_bits=bits
    )
    assert actual.flatten().tolist() == [0, 0, 1, 1, 255]
