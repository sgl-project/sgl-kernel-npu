"""Public interface for engram_offload_dequant."""

import torch

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_triton_fn = None
_torch_native_fn = None


@register_impl(
    "embedding.engram_offload_dequant",
    "auto",
    supported_generations={Generation.ARCH35},
)
@register_impl(
    "embedding.engram_offload_dequant",
    "triton",
    supported_generations={Generation.ARCH35},
)
def _triton_impl(*args, **kwargs):
    global _triton_fn
    if _triton_fn is None:
        from ...implementation.triton.embedding.engram_offload_dequant import (
            engram_offload_dequant,
        )

        _triton_fn = engram_offload_dequant
    return _triton_fn(*args, **kwargs)


@register_impl(
    "embedding.engram_offload_dequant",
    "torch_native",
    supported_generations={Generation.ARCH35},
)
def _torch_native_impl(*args, **kwargs):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.embedding.engram_offload_dequant import (
            engram_offload_dequant,
        )

        _torch_native_fn = engram_offload_dequant
    return _torch_native_fn(*args, **kwargs)


@register_operator("embedding.engram_offload_dequant")
def engram_offload_dequant(staging, scale, ids, out, *, num_embed, impl="auto"):
    """Decode gathered E4M3FN rows with E8M0 scales on Ascend 950.

    Args:
        staging: Contiguous uint8 [T*C*D] payload in lookup order.
        scale: Contiguous uint8 [num_embed, D/32] E8M0 bytes.
        ids: Strided int64 [T, C] scale row IDs.
        out: Contiguous BF16 [T, C, D] destination. D is a power of two >= 32.
        num_embed: Positive scale table row count.
        impl: "auto" selects Triton. "torch_native" uses a CPU reference.

    Returns:
        None. Writes out in place, zeroing rows with invalid IDs.
    """
    if ids.ndim != 2 or ids.dtype != torch.int64:
        raise ValueError("ids must be int64 [T, C]")
    if out.ndim != 3 or out.shape[:2] != ids.shape or out.dtype != torch.bfloat16:
        raise ValueError("out must be BF16 [T, C, D]")
    dim = out.shape[-1]
    if dim < 32 or dim & (dim - 1):
        raise ValueError("D must be a power of two >= 32")
    if (
        type(num_embed) is not int
        or num_embed <= 0
        or scale.shape != (num_embed, dim // 32)
        or scale.dtype != torch.uint8
    ):
        raise ValueError("scale must be uint8 [num_embed, D/32] with at least one row")
    if staging.shape != (ids.numel() * dim,) or staging.dtype != torch.uint8:
        raise ValueError("staging must be uint8 [T*C*D]")
    if any(
        buf.device != ids.device or not buf.is_contiguous()
        for buf in (out, staging, scale)
    ):
        raise ValueError("out, staging and scale must be contiguous on the ids device")
    return get_impl_by_name("embedding.engram_offload_dequant", impl)(
        staging, scale, ids, out, num_embed=num_embed
    )
