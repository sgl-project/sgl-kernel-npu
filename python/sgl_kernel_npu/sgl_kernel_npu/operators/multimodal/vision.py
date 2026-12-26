# SPDX-License-Identifier: Apache-2.0
"""Vision primitives. Image grouping and reduction order belong to the caller."""

from functools import cache

import torch

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_VISION_ARCHS = {Generation.ARCH22, Generation.ARCH35}
# RoPE and both normalization kernels stage complete rows in unified buffer.
_MAX_ROW_WIDTH = 1024
# Source and destination offsets in the Triton kernels are signed int32.
_INDEX_LIMIT = 1 << 31
_FP32 = torch.finfo(torch.float32)


@cache
def _triton():
    from ...implementation.triton.multimodal import vision

    return vision


@cache
def _native():
    from ...implementation.torch_native.multimodal import vision

    return vision


def _check_tensor(name, tensor, shape, dtype, device):
    if (
        tensor.shape != shape
        or tensor.dtype != dtype
        or tensor.device != device
        or not tensor.is_contiguous()
    ):
        raise ValueError(
            f"{name} must be contiguous {dtype} with shape {tuple(shape)} on {device}"
        )


def _check_input(x, *, ndim=2):
    if (
        x.device.type != "npu"
        or x.dtype != torch.bfloat16
        or x.ndim != ndim
        or not x.is_contiguous()
    ):
        raise ValueError(f"expected a contiguous {ndim}D BF16 tensor on NPU")
    if not 0 < x.numel() < _INDEX_LIMIT:
        raise ValueError("expected a nonempty tensor with fewer than 2**31 elements")


def _check_row_width(width):
    if width > _MAX_ROW_WIDTH or width & (width - 1):
        raise ValueError(f"row width must be a power of two up to {_MAX_ROW_WIDTH}")


@register_impl("multimodal.split_qkv_rope", "auto", supported_generations=_VISION_ARCHS)
@register_impl(
    "multimodal.split_qkv_rope", "triton", supported_generations=_VISION_ARCHS
)
def _split_qkv_rope_triton(projection, cos, sin, *, out):
    return _triton().split_qkv_rope(projection, cos, sin, out=out)


@register_impl(
    "multimodal.split_qkv_rope", "torch_native", supported_generations=_VISION_ARCHS
)
def _split_qkv_rope_native(projection, cos, sin, *, out):
    return _native().split_qkv_rope(projection, cos, sin, out=out)


@register_operator("multimodal.split_qkv_rope")
def split_qkv_rope(projection, cos, sin, *, out, impl="auto"):
    """Split BF16 QKV or KV and rotate the two halves of each Q/K head.

    projection is [T, parts*H*D]. FP32 cos and sin are [T, D/2] or
    [T, D] with the same layout. out holds two or three contiguous BF16
    [T,H,D] destinations in projection order. Only the first D/2 table
    columns are read. Returns out. auto uses Triton."""
    _check_input(projection)
    if len(out) not in (2, 3) or out[0].ndim != 3:
        raise ValueError("out must contain two or three [tokens, heads, dim] tensors")
    tokens, heads, dim = out[0].shape
    if projection.shape != (tokens, len(out) * heads * dim) or dim < 4:
        raise ValueError(
            "projection must match the output heads and head dimension >= 4"
        )
    _check_row_width(heads * dim)
    if cos.shape not in ((tokens, dim // 2), (tokens, dim)):
        raise ValueError("cos must contain half or all of each head per token")
    for name, table in (("cos", cos), ("sin", sin)):
        _check_tensor(name, table, cos.shape, torch.float32, projection.device)
    for dest in out:
        _check_tensor("out", dest, out[0].shape, torch.bfloat16, projection.device)
    return get_impl_by_name("multimodal.split_qkv_rope", impl)(
        projection, cos, sin, out=out
    )


@register_impl(
    "multimodal.packed_silu_mul", "auto", supported_generations=_VISION_ARCHS
)
@register_impl(
    "multimodal.packed_silu_mul", "triton", supported_generations=_VISION_ARCHS
)
def _packed_silu_mul_triton(x, *, out=None):
    return _triton().packed_silu_mul(x, out=out)


@register_impl(
    "multimodal.packed_silu_mul", "torch_native", supported_generations=_VISION_ARCHS
)
def _packed_silu_mul_native(x, *, out=None):
    return _native().packed_silu_mul(x, out=out)


@register_operator("multimodal.packed_silu_mul")
def packed_silu_mul(x, *, out=None, impl="auto"):
    """Return BF16 SiLU(gate) * up from contiguous BF16 [T, 2*D] rows.

    SiLU rounds to BF16 before multiplication. A separate contiguous
    BF16 [T, D] destination may be supplied for direct placement.
    """
    _check_input(x)
    if x.shape[1] % 2:
        raise ValueError("packed gate and up projections require an even width")
    if out is not None:
        _check_tensor("out", out, (x.shape[0], x.shape[1] // 2), x.dtype, x.device)
    return get_impl_by_name("multimodal.packed_silu_mul", impl)(x, out=out)


@register_impl(
    "multimodal.add_residual_square", "auto", supported_generations=_VISION_ARCHS
)
@register_impl(
    "multimodal.add_residual_square", "triton", supported_generations=_VISION_ARCHS
)
def _add_residual_square_triton(x, branch, *, out):
    return _triton().add_residual_square(x, branch, out=out)


@register_impl(
    "multimodal.add_residual_square",
    "torch_native",
    supported_generations=_VISION_ARCHS,
)
def _add_residual_square_native(x, branch, *, out):
    return _native().add_residual_square(x, branch, out=out)


@register_operator("multimodal.add_residual_square")
def add_residual_square(x, branch, *, out, impl="auto"):
    """Add BF16 [T,D] rows and square the rounded result in FP32.

    out is a pair of contiguous [T,D] buffers (BF16 residual, FP32 squares).
    The residual may reuse x exactly. Returns out. auto uses Triton."""
    _check_input(x)
    _check_row_width(x.shape[1])
    residual, squares = out
    _check_tensor("branch", branch, x.shape, torch.bfloat16, x.device)
    _check_tensor("residual", residual, x.shape, torch.bfloat16, x.device)
    _check_tensor("squares", squares, x.shape, torch.float32, x.device)
    return get_impl_by_name("multimodal.add_residual_square", impl)(x, branch, out=out)


@register_impl(
    "multimodal.rmsnorm_from_mean_square", "auto", supported_generations=_VISION_ARCHS
)
@register_impl(
    "multimodal.rmsnorm_from_mean_square", "triton", supported_generations=_VISION_ARCHS
)
def _rmsnorm_from_mean_square_triton(x, mean_square, weight, eps, *, out):
    return _triton().rmsnorm_from_mean_square(x, mean_square, weight, eps, out=out)


@register_impl(
    "multimodal.rmsnorm_from_mean_square",
    "torch_native",
    supported_generations=_VISION_ARCHS,
)
def _rmsnorm_from_mean_square_native(x, mean_square, weight, eps, *, out):
    return _native().rmsnorm_from_mean_square(x, mean_square, weight, eps, out=out)


@register_operator("multimodal.rmsnorm_from_mean_square")
def rmsnorm_from_mean_square(x, mean_square, weight, eps, *, out, impl="auto"):
    """Scale BF16 [T,D] rows using FP32 [T,1] mean squares and [D] weights.

    eps must be a positive normal FP32 value. Writes and returns contiguous BF16
    [T,D] out. auto uses Triton."""
    _check_norm_inputs(x, weight, eps)
    _check_tensor("mean_square", mean_square, (x.shape[0], 1), torch.float32, x.device)
    _check_tensor("out", out, x.shape, x.dtype, x.device)
    return get_impl_by_name("multimodal.rmsnorm_from_mean_square", impl)(
        x, mean_square, weight, eps, out=out
    )


def _check_norm_inputs(x, weight, eps):
    _check_input(x)
    width = x.shape[1]
    _check_row_width(width)
    if not isinstance(eps, float) or not _FP32.tiny <= eps <= _FP32.max:
        raise ValueError("eps must be a positive, normal FP32 float")
    _check_tensor("weight", weight, (width,), torch.float32, x.device)


# On arch35 the mean reduction order depends on the original image grid.
# Use add_residual_square and rmsnorm_from_mean_square there instead.
@register_impl(
    "multimodal.add_rmsnorm", "auto", supported_generations={Generation.ARCH22}
)
@register_impl(
    "multimodal.add_rmsnorm", "triton", supported_generations={Generation.ARCH22}
)
def _add_rmsnorm_triton(x, branch, weight, eps, *, out):
    return _triton().add_rmsnorm(x, branch, weight, eps, out=out)


@register_impl(
    "multimodal.add_rmsnorm", "torch_native", supported_generations={Generation.ARCH22}
)
def _add_rmsnorm_native(x, branch, weight, eps, *, out):
    return _native().add_rmsnorm(x, branch, weight, eps, out=out)


@register_operator("multimodal.add_rmsnorm")
def add_rmsnorm(x, branch, weight, eps, *, out, impl="auto"):
    """Add BF16 rows and normalize the rounded residual on Ascend 910C.

    out contains the BF16 residual and normalized output. The residual
    may alias x exactly. Weight and the row mean squares use FP32.
    """
    _check_norm_inputs(x, weight, eps)
    residual, normalized = out
    _check_tensor("branch", branch, x.shape, x.dtype, x.device)
    _check_tensor("residual", residual, x.shape, x.dtype, x.device)
    _check_tensor("normalized", normalized, x.shape, x.dtype, x.device)
    return get_impl_by_name("multimodal.add_rmsnorm", impl)(
        x, branch, weight, eps, out=out
    )


@register_impl(
    "multimodal.transpose_vision_groups",
    "auto",
    supported_generations={Generation.ARCH22},
)
@register_impl(
    "multimodal.transpose_vision_groups",
    "triton",
    supported_generations={Generation.ARCH22},
)
def _transpose_vision_groups_triton(x, *, out):
    return _triton().transpose_vision_groups(x, out=out)


@register_impl(
    "multimodal.transpose_vision_groups",
    "torch_native",
    supported_generations={Generation.ARCH22},
)
def _transpose_vision_groups_native(x, *, out):
    return _native().transpose_vision_groups(x, out=out)


@register_operator("multimodal.transpose_vision_groups")
def transpose_vision_groups(x, *, out, impl="auto"):
    """Swap the first two axes of a contiguous BF16 tensor on Ascend 910C.

    Pack interleaved groups for exchange or restore row order into a
    separate contiguous output. Each group's channels stay together.
    """
    _check_input(x, ndim=3)
    first, second, width = x.shape
    _check_row_width(width)
    _check_tensor("out", out, (second, first, width), x.dtype, x.device)
    return get_impl_by_name("multimodal.transpose_vision_groups", impl)(x, out=out)


@register_impl(
    "multimodal.resample_rows_u8", "auto", supported_generations={Generation.ARCH22}
)
@register_impl(
    "multimodal.resample_rows_u8", "triton", supported_generations={Generation.ARCH22}
)
def _resample_rows_triton(x, indices, weights, *, precision_bits):
    return _triton().resample_rows_u8(
        x, indices, weights, precision_bits=precision_bits
    )


@register_impl(
    "multimodal.resample_rows_u8",
    "torch_native",
    supported_generations={Generation.ARCH22},
)
def _resample_rows_native(x, indices, weights, *, precision_bits):
    return _native().resample_rows_u8(
        x, indices, weights, precision_bits=precision_bits
    )


@register_operator("multimodal.resample_rows_u8")
def resample_rows_u8(x, indices, weights, *, precision_bits, impl="auto"):
    """Filter uint8 rows with signed fixed-point weights on Ascend 910C.

    Each [tap, output row] entry selects a source row, clamped to the
    input extent. Coefficients must keep the rounded sum within int32.
    """
    if x.device.type != "npu" or x.ndim != 2 or indices.ndim != 2:
        raise ValueError("expected NPU matrices for pixels and row filters")
    _check_tensor("x", x, x.shape, torch.uint8, x.device)
    _check_tensor("indices", indices, indices.shape, torch.int32, x.device)
    _check_tensor("weights", weights, indices.shape, torch.int32, x.device)
    sizes = (x.numel(), indices.numel(), indices.shape[1] * x.shape[1])
    if min(sizes) == 0 or max(sizes) >= _INDEX_LIMIT:
        raise ValueError("expected nonempty matrices with fewer than 2**31 elements")
    if not 1 <= precision_bits <= 31:
        raise ValueError("precision_bits must be between 1 and 31")
    return get_impl_by_name("multimodal.resample_rows_u8", impl)(
        x, indices, weights, precision_bits=precision_bits
    )
