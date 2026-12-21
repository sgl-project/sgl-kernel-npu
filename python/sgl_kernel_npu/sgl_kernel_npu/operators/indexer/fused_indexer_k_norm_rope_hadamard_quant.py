"""Public fused DSA Indexer K-path Norm + RoPE + Hadamard + INT8 quantization operator."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch

from ..utils.registry import get_impl_by_name, register_impl, register_operator

_HEAD_DIM = 128
_ROPE_DIM = 64

_triton_fn = None
_torch_native_fn = None


@register_impl("indexer.fused_indexer_k_norm_rope_hadamard_quant", "auto")
@register_impl("indexer.fused_indexer_k_norm_rope_hadamard_quant", "triton")
def _triton_impl(
    k_proj: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_bias: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
    positions: Optional[torch.Tensor] = None,
    cos_sin_cache: Optional[torch.Tensor] = None,
    hadamard: Optional[torch.Tensor] = None,
    *,
    is_rms_norm: bool = True,
    is_neox_style: bool = True,
    do_quant: bool = True,
    dst_dtype: torch.dtype = torch.int8,
    scale_dtype: torch.dtype = torch.float32,
    hadamard_is_prepared: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    global _triton_fn
    if _triton_fn is None:
        from ...implementation.triton.indexer.fused_indexer_k_norm_rope_hadamard_quant import (
            fused_indexer_k_norm_rope_hadamard_quant as fn,
        )

        _triton_fn = fn

    return _triton_fn(
        k_proj,
        norm_weight,
        norm_bias,
        eps,
        positions,
        cos_sin_cache,
        hadamard,
        is_rms_norm=is_rms_norm,
        is_neox_style=is_neox_style,
        do_quant=do_quant,
        dst_dtype=dst_dtype,
        scale_dtype=scale_dtype,
        hadamard_is_prepared=hadamard_is_prepared,
    )


@register_impl("indexer.fused_indexer_k_norm_rope_hadamard_quant", "torch_native")
def _torch_native_impl(
    k_proj: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_bias: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
    positions: Optional[torch.Tensor] = None,
    cos_sin_cache: Optional[torch.Tensor] = None,
    hadamard: Optional[torch.Tensor] = None,
    *,
    is_rms_norm: bool = True,
    is_neox_style: bool = True,
    do_quant: bool = True,
    dst_dtype: torch.dtype = torch.int8,
    scale_dtype: torch.dtype = torch.float32,
    hadamard_is_prepared: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.indexer.fused_indexer_k_norm_rope_hadamard_quant import (
            fused_indexer_k_norm_rope_hadamard_quant as fn,
        )

        _torch_native_fn = fn

    return _torch_native_fn(
        k_proj,
        norm_weight,
        norm_bias,
        eps,
        positions,
        cos_sin_cache,
        hadamard,
        is_rms_norm=is_rms_norm,
        is_neox_style=is_neox_style,
        do_quant=do_quant,
        dst_dtype=dst_dtype,
        scale_dtype=scale_dtype,
        hadamard_is_prepared=hadamard_is_prepared,
    )


@register_operator("indexer.fused_indexer_k_norm_rope_hadamard_quant")
def fused_indexer_k_norm_rope_hadamard_quant(
    k_proj: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_bias: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
    positions: Optional[torch.Tensor] = None,
    cos_sin_cache: Optional[torch.Tensor] = None,
    hadamard: Optional[torch.Tensor] = None,
    *,
    is_rms_norm: bool = True,
    is_neox_style: bool = True,
    do_quant: bool = True,
    dst_dtype: torch.dtype = torch.int8,
    scale_dtype: torch.dtype = torch.float32,
    hadamard_is_prepared: bool = False,
    impl: str = "auto",
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Fuse DSA Indexer K-path Norm, 64-dim partial RoPE, Hadamard, and INT8 quant.

    The default ``impl="auto"`` selects Triton; ``"torch_native"`` selects the
    independent PyTorch reference.

    Args:
        k_proj (torch.Tensor): Projected key tensor of shape ``[bs, 128]`` or
            ``[bs, 1, 128]`` and dtype ``torch.bfloat16``.
        norm_weight (torch.Tensor): Normalization weight vector of shape
            ``[128]``, floating point dtype.
        norm_bias (torch.Tensor | None): Optional LayerNorm bias vector of shape
            ``[128]``, floating point dtype. Ignored when ``is_rms_norm=True``.
        eps (float): Positive finite epsilon added to variance / mean square.
        positions (torch.Tensor | None): Token position indices of shape
            ``[bs]`` and dtype ``torch.int32`` or ``torch.int64``. Pass ``None``
            together with ``cos_sin_cache=None`` to skip rotary embedding.
        cos_sin_cache (torch.Tensor | None): Rotary cache of shape
            ``[max_pos, >=64]`` (first 32 columns cos, next 32 sin), floating
            point dtype. Must match ``positions`` presence.
        hadamard (torch.Tensor | None): Optional Hadamard transform matrix of
            shape ``[128, 128]`` and floating point dtype (cast to BF16).
            Ignored when ``do_quant=False`` or ``None``.
        is_rms_norm (bool): ``True`` for RMSNorm, ``False`` for LayerNorm.
        is_neox_style (bool): ``True`` for NeoX split-half rotary layout,
            ``False`` for interleaved even/odd rotary layout.
        do_quant (bool): ``True`` to emit symmetric per-row INT8 keys and
            scales; ``False`` to emit BF16 keys with ``None`` scale.
        dst_dtype (torch.dtype): Target quantized dtype; must be ``torch.int8``
            when ``do_quant=True``.
        scale_dtype (torch.dtype): Output scale dtype, ``torch.float16`` or
            ``torch.float32``.
        hadamard_is_prepared (bool): ``True`` when ``hadamard`` rows are already
            permuted to ``[even_rope(32), odd_rope(32), nope(64)]`` for
            interleaved RoPE.
        impl (str): Backend implementation name: ``"auto"``, ``"triton"``, or
            ``"torch_native"``.

    Returns:
        tuple[torch.Tensor, torch.Tensor | None]: ``(k_out, k_scale)`` where
        ``k_out`` has shape ``[bs, 1, 128]`` (``torch.int8`` if
        ``do_quant=True``, else ``torch.bfloat16``), and ``k_scale`` has shape
        ``[bs]`` with dtype ``scale_dtype`` (or ``None`` when
        ``do_quant=False``).
    """
    impl_fn = get_impl_by_name("indexer.fused_indexer_k_norm_rope_hadamard_quant", impl)

    if (
        k_proj.ndim not in (2, 3)
        or k_proj.shape[-1] != _HEAD_DIM
        or (k_proj.ndim == 3 and k_proj.shape[1] != 1)
    ):
        raise ValueError(
            f"Expected k_proj of shape [bs, 128] or [bs, 1, 128], got {tuple(k_proj.shape)}"
        )
    if k_proj.dtype != torch.bfloat16:
        raise ValueError(
            f"Expected k_proj with dtype torch.bfloat16, got {k_proj.dtype}"
        )
    if norm_weight.ndim != 1 or norm_weight.shape[0] != _HEAD_DIM:
        raise ValueError(
            f"Expected norm_weight of shape (128,), got {tuple(norm_weight.shape)}"
        )
    if (
        norm_bias is not None
        and not is_rms_norm
        and (norm_bias.ndim != 1 or norm_bias.shape[0] != _HEAD_DIM)
    ):
        raise ValueError(
            f"Expected norm_bias of shape (128,), got {tuple(norm_bias.shape)}"
        )
    if not (isinstance(eps, (int, float)) and math.isfinite(eps) and eps > 0.0):
        raise ValueError(f"Expected finite positive eps, got {eps}")
    if (positions is None) != (cos_sin_cache is None):
        raise ValueError(
            "positions and cos_sin_cache must both be provided or both be None"
        )
    if positions is not None:
        if positions.ndim != 1 or positions.shape[0] != k_proj.shape[0]:
            raise ValueError(
                f"Expected positions of shape [{k_proj.shape[0]}], got {tuple(positions.shape)}"
            )
        if cos_sin_cache.ndim != 2 or cos_sin_cache.shape[1] < _ROPE_DIM:
            raise ValueError(
                "Expected 2D cos_sin_cache with second dim >= 64, "
                f"got {tuple(cos_sin_cache.shape)}"
            )
    if do_quant:
        if dst_dtype != torch.int8:
            raise ValueError(
                f"Only dst_dtype=torch.int8 is supported when do_quant=True, got {dst_dtype}"
            )
        if scale_dtype not in (torch.float16, torch.float32):
            raise ValueError(
                f"Expected scale_dtype in (torch.float16, torch.float32), got {scale_dtype}"
            )
        if hadamard is not None:
            if hadamard.ndim != 2 or hadamard.shape != (_HEAD_DIM, _HEAD_DIM):
                raise ValueError(
                    f"Expected hadamard of shape (128, 128), got {tuple(hadamard.shape)}"
                )
            if hadamard_is_prepared and (is_neox_style or positions is None):
                raise ValueError(
                    "hadamard_is_prepared=True requires interleaved RoPE "
                    "(is_neox_style=False with positions and cos_sin_cache provided)"
                )

    return impl_fn(
        k_proj,
        norm_weight,
        norm_bias,
        eps,
        positions,
        cos_sin_cache,
        hadamard,
        is_rms_norm=is_rms_norm,
        is_neox_style=is_neox_style,
        do_quant=do_quant,
        dst_dtype=dst_dtype,
        scale_dtype=scale_dtype,
        hadamard_is_prepared=hadamard_is_prepared,
    )
