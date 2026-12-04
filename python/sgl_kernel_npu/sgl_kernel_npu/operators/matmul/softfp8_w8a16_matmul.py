"""Public Soft-FP8 W8A16 blockwise-scaled matmul with implementation selection."""

import torch

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_OP_NAME = "matmul.softfp8_w8a16_matmul"
_A2_A3_ONLY = {Generation.ARCH22}
_BLOCK_SIZE = 128
_UINT32_MAX = 2**32 - 1
_torch_native_fn = None


@register_impl(_OP_NAME, "auto", supported_generations=_A2_A3_ONLY)
@register_impl(_OP_NAME, "ascendc", supported_generations=_A2_A3_ONLY)
def _ascendc_impl(mat1, mat2, scale, out_dtype):
    return torch.ops.npu.softfp8_w8a16_matmul(mat1, mat2, scale, out_dtype)


@register_impl(_OP_NAME, "torch_native")
def _torch_native_impl(mat1, mat2, scale, out_dtype):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.matmul.softfp8_w8a16_matmul import (
            softfp8_w8a16_matmul as reference,
        )

        _torch_native_fn = reference
    return _torch_native_fn(mat1, mat2, scale, out_dtype)


@register_operator(_OP_NAME)
def softfp8_w8a16_matmul(mat1, mat2, scale, out_dtype="bf16", *, impl="auto"):
    """Compute BF16 x blockwise-scaled Soft-FP8 E4M3FN matrix multiplication.

    ``auto`` selects ``ascendc`` on arch22 (Ascend A2/A3) without silent
    fallback. Weights are stored as raw FP8 E4M3FN bit patterns in ``uint8``
    and dequantized on the fly with per-128x128 FP32 block scales before BF16
    matrix multiplication with FP32 accumulation.

    Args:
        mat1: Contiguous ``torch.bfloat16`` activation tensor of shape ``[M, K]``.
        mat2: Contiguous ``torch.uint8`` weight tensor of shape ``[K, N]``
            containing raw FP8 E4M3FN bit patterns.
        scale: Contiguous ``torch.float32`` block-scale tensor of shape
            ``[ceil(K / 128), ceil(N / 128)]``.
        out_dtype: Output dtype name. Currently only ``"bf16"`` (or
            ``"bfloat16"``) is supported. Default ``"bf16"``.
        impl: Keyword-only backend selector. ``"auto"`` (default) selects
            ``"ascendc"`` on arch22; ``"ascendc"`` selects the Ascend C
            operator; ``"torch_native"`` selects the independent PyTorch
            reference.

    Returns:
        Newly allocated contiguous ``torch.bfloat16`` tensor of shape ``[M, N]``.
    """
    if not all(isinstance(t, torch.Tensor) for t in (mat1, mat2, scale)):
        raise TypeError("mat1, mat2 and scale must be torch.Tensor instances")
    if not isinstance(out_dtype, str):
        raise TypeError("out_dtype must be a string, got " + type(out_dtype).__name__)
    if out_dtype not in ("bf16", "bfloat16"):
        raise ValueError(
            f"softfp8_w8a16_matmul only supports bf16 output dtype, got {out_dtype!r}"
        )
    if mat2.device != mat1.device or scale.device != mat1.device:
        raise ValueError("mat1, mat2 and scale must be on the same device")
    if mat1.dtype != torch.bfloat16:
        raise ValueError(f"mat1 must be bfloat16, got {mat1.dtype}")
    if mat2.dtype != torch.uint8:
        raise ValueError(
            f"mat2 must be uint8 storing fp8 e4m3fn bits, got {mat2.dtype}"
        )
    if scale.dtype != torch.float32:
        raise ValueError(f"scale must be float32, got {scale.dtype}")
    if mat1.ndim != 2 or mat2.ndim != 2 or scale.ndim != 2:
        raise ValueError("mat1, mat2 and scale must be 2D tensors")
    if not (mat1.is_contiguous() and mat2.is_contiguous() and scale.is_contiguous()):
        raise ValueError("mat1, mat2 and scale must be contiguous")

    m, k = mat1.shape
    w_k, n = mat2.shape
    if k <= 0 or n <= 0:
        raise ValueError(f"K and N must be positive, got K={k}, N={n}")
    if w_k != k:
        raise ValueError(
            f"weight shape mismatch: expect mat2.shape[0] == {k}, got {w_k}"
        )
    scale_k = (k + _BLOCK_SIZE - 1) // _BLOCK_SIZE
    scale_n = (n + _BLOCK_SIZE - 1) // _BLOCK_SIZE
    if tuple(scale.shape) != (scale_k, scale_n):
        raise ValueError(
            f"scale shape mismatch: expect {(scale_k, scale_n)}, got {tuple(scale.shape)}"
        )
    if any(dim > _UINT32_MAX for dim in (m, k, n)):
        raise ValueError("M, K and N must fit uint32_t")

    return get_impl_by_name(_OP_NAME, impl)(mat1, mat2, scale, out_dtype)
