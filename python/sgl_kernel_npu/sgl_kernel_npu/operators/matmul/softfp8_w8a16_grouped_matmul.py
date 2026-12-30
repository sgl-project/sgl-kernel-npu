"""Public Soft-FP8 W8A16 blockwise-scaled grouped matmul with implementation selection."""

import torch

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_OP_NAME = "matmul.softfp8_w8a16_grouped_matmul"
_ARCH22_ONLY = {Generation.ARCH22}
_BLOCK_SIZE = 128
_UINT32_MAX = 2**32 - 1
_torch_native_fn = None


@register_impl(_OP_NAME, "auto", supported_generations=_ARCH22_ONLY)
@register_impl(_OP_NAME, "ascendc", supported_generations=_ARCH22_ONLY)
def _ascendc_impl(mat1, mat2, scale, group_list, out_dtype):
    return torch.ops.npu.softfp8_w8a16_grouped_matmul(
        mat1, mat2, scale, group_list, out_dtype
    )


@register_impl(_OP_NAME, "torch_native")
def _torch_native_impl(mat1, mat2, scale, group_list, out_dtype):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.matmul.softfp8_w8a16_grouped_matmul import (
            softfp8_w8a16_grouped_matmul as reference,
        )

        _torch_native_fn = reference
    return _torch_native_fn(mat1, mat2, scale, group_list, out_dtype)


@register_operator(_OP_NAME)
def softfp8_w8a16_grouped_matmul(
    mat1, mat2, scale, group_list, out_dtype="bf16", *, impl="auto"
):
    """Compute grouped BF16 x blockwise-scaled Soft-FP8 E4M3FN matrix multiplication.

    ``auto`` selects ``ascendc`` on arch22 (2201) without silent
    fallback. Tokens are partitioned along the M axis according to the
    cumulative row boundaries in ``group_list``, and each expert's weights are
    dequantized from raw FP8 E4M3FN bits with per-128x128 FP32 block scales.

    Args:
        mat1: Contiguous ``torch.bfloat16`` activation tensor of shape ``[M, K]``.
        mat2: Contiguous ``torch.uint8`` expert weight tensor of shape
            ``[G, K, N]`` containing raw FP8 E4M3FN bit patterns.
        scale: Contiguous ``torch.float32`` block-scale tensor of shape
            ``[G, ceil(K / 128), ceil(N / 128)]``.
        group_list: Contiguous 1D ``torch.int64`` tensor of shape ``[G]``
            containing non-decreasing cumulative token end indices in
            ``[0, M]`` with ``group_list[-1] == M``.
        out_dtype: Output dtype name. Currently only ``"bf16"`` (or
            ``"bfloat16"``) is supported. Default ``"bf16"``.
        impl: Keyword-only backend selector. ``"auto"`` (default) selects
            ``"ascendc"`` on arch22; ``"ascendc"`` selects the Ascend C
            operator; ``"torch_native"`` selects the independent PyTorch
            reference.

    Returns:
        Newly allocated contiguous ``torch.bfloat16`` tensor of shape ``[M, N]``.
    """
    if not all(isinstance(t, torch.Tensor) for t in (mat1, mat2, scale, group_list)):
        raise TypeError(
            "mat1, mat2, scale and group_list must be torch.Tensor instances"
        )
    if not isinstance(out_dtype, str):
        raise TypeError("out_dtype must be a string, got " + type(out_dtype).__name__)
    if out_dtype not in ("bf16", "bfloat16"):
        raise ValueError(
            "softfp8_w8a16_grouped_matmul only supports bf16 output dtype, "
            f"got {out_dtype!r}"
        )
    if (
        mat2.device != mat1.device
        or scale.device != mat1.device
        or group_list.device != mat1.device
    ):
        raise ValueError("mat1, mat2, scale and group_list must be on the same device")
    if mat1.dtype != torch.bfloat16:
        raise ValueError(f"mat1 must be bfloat16, got {mat1.dtype}")
    if mat2.dtype != torch.uint8:
        raise ValueError(
            f"mat2 must be uint8 storing fp8 e4m3fn bits, got {mat2.dtype}"
        )
    if scale.dtype != torch.float32:
        raise ValueError(f"scale must be float32, got {scale.dtype}")
    if group_list.dtype != torch.int64:
        raise ValueError(f"group_list must be int64, got {group_list.dtype}")
    if mat1.ndim != 2 or mat2.ndim != 3 or scale.ndim != 3 or group_list.ndim != 1:
        raise ValueError(
            "expected mat1 [M, K], mat2 [G, K, N], scale [G, ceil(K/128), ceil(N/128)], "
            "group_list [G]"
        )
    if not (
        mat1.is_contiguous()
        and mat2.is_contiguous()
        and scale.is_contiguous()
        and group_list.is_contiguous()
    ):
        raise ValueError("mat1, mat2, scale and group_list must be contiguous")

    m, k = mat1.shape
    g, w_k, n = mat2.shape
    if g <= 0 or k <= 0 or n <= 0:
        raise ValueError(f"G, K and N must be positive, got G={g}, K={k}, N={n}")
    if w_k != k:
        raise ValueError(
            f"weight shape mismatch: expect mat2.shape[1] == {k}, got {w_k}"
        )
    scale_k = (k + _BLOCK_SIZE - 1) // _BLOCK_SIZE
    scale_n = (n + _BLOCK_SIZE - 1) // _BLOCK_SIZE
    if tuple(scale.shape) != (g, scale_k, scale_n):
        raise ValueError(
            f"scale shape mismatch: expect {(g, scale_k, scale_n)}, got {tuple(scale.shape)}"
        )
    if group_list.shape[0] != g:
        raise ValueError(
            f"group_list length mismatch: expect {g}, got {group_list.shape[0]}"
        )
    if any(dim > _UINT32_MAX for dim in (g, m, k, n)):
        raise ValueError("G, M, K and N must fit uint32_t")

    return get_impl_by_name(_OP_NAME, impl)(mat1, mat2, scale, group_list, out_dtype)
