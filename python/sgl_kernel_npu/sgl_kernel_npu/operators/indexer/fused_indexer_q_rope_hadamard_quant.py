"""Public fused DSA Indexer Q-path RoPE + Hadamard + INT8 quantization operator."""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from ..utils.registry import get_impl_by_name, register_impl, register_operator

_HEAD_DIM = 128
_ROPE_DIM = 64

_triton_fn = None
_torch_native_fn = None


@register_impl("indexer.fused_indexer_q_rope_hadamard_quant", "auto")
@register_impl("indexer.fused_indexer_q_rope_hadamard_quant", "triton")
def _triton_impl(
    q: torch.Tensor,
    positions: Optional[torch.Tensor] = None,
    cos_sin_cache: Optional[torch.Tensor] = None,
    hadamard: Optional[torch.Tensor] = None,
    *,
    is_neox_style: bool = True,
    do_quant: bool = True,
    dst_dtype: torch.dtype = torch.int8,
    scale_dtype: torch.dtype = torch.float16,
    hadamard_is_prepared: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    global _triton_fn
    if _triton_fn is None:
        from ...implementation.triton.indexer.fused_indexer_q_rope_hadamard_quant import (
            fused_indexer_q_rope_hadamard_quant as fn,
        )

        _triton_fn = fn

    return _triton_fn(
        q,
        positions,
        cos_sin_cache,
        hadamard,
        is_neox_style=is_neox_style,
        do_quant=do_quant,
        dst_dtype=dst_dtype,
        scale_dtype=scale_dtype,
        hadamard_is_prepared=hadamard_is_prepared,
    )


@register_impl("indexer.fused_indexer_q_rope_hadamard_quant", "torch_native")
def _torch_native_impl(
    q: torch.Tensor,
    positions: Optional[torch.Tensor] = None,
    cos_sin_cache: Optional[torch.Tensor] = None,
    hadamard: Optional[torch.Tensor] = None,
    *,
    is_neox_style: bool = True,
    do_quant: bool = True,
    dst_dtype: torch.dtype = torch.int8,
    scale_dtype: torch.dtype = torch.float16,
    hadamard_is_prepared: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.indexer.fused_indexer_q_rope_hadamard_quant import (
            fused_indexer_q_rope_hadamard_quant as fn,
        )

        _torch_native_fn = fn

    return _torch_native_fn(
        q,
        positions,
        cos_sin_cache,
        hadamard,
        is_neox_style=is_neox_style,
        do_quant=do_quant,
        dst_dtype=dst_dtype,
        scale_dtype=scale_dtype,
        hadamard_is_prepared=hadamard_is_prepared,
    )


@register_operator("indexer.fused_indexer_q_rope_hadamard_quant")
def fused_indexer_q_rope_hadamard_quant(
    q: torch.Tensor,
    positions: Optional[torch.Tensor] = None,
    cos_sin_cache: Optional[torch.Tensor] = None,
    hadamard: Optional[torch.Tensor] = None,
    *,
    is_neox_style: bool = True,
    do_quant: bool = True,
    dst_dtype: torch.dtype = torch.int8,
    scale_dtype: torch.dtype = torch.float16,
    hadamard_is_prepared: bool = False,
    impl: str = "auto",
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Fuse DSA Indexer Q-path 64-dim partial RoPE, 128-pt Hadamard, and INT8 quant.

    The default ``impl="auto"`` selects Triton; ``"torch_native"`` selects the
    independent PyTorch reference.

    Args:
        q (torch.Tensor): Input query tensor of shape ``[bs, n_heads, 128]``
            and dtype ``torch.bfloat16``.
        positions (torch.Tensor | None): Token position indices of shape
            ``[bs]`` and dtype ``torch.int32`` or ``torch.int64``. Pass ``None``
            together with ``cos_sin_cache=None`` to skip rotary embedding.
        cos_sin_cache (torch.Tensor | None): Rotary cache of shape
            ``[max_pos, >=64]`` (first 32 columns cos, next 32 sin), floating
            point dtype. Must match ``positions`` presence.
        hadamard (torch.Tensor | None): Optional Hadamard transform matrix of
            shape ``[128, 128]`` and floating point dtype (cast to BF16).
            Ignored when ``do_quant=False`` or ``None``.
        is_neox_style (bool): ``True`` for NeoX split-half rotary layout,
            ``False`` for interleaved even/odd rotary layout.
        do_quant (bool): ``True`` to emit symmetric per-row INT8 activations
            and scales; ``False`` to emit BF16 rotary queries with ``None`` scale.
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
        tuple[torch.Tensor, torch.Tensor | None]: ``(q_out, q_scale)`` where
        ``q_out`` has shape ``[bs, n_heads, 128]`` (``torch.int8`` if
        ``do_quant=True``, else ``torch.bfloat16``), and ``q_scale`` has shape
        ``[bs, n_heads]`` with dtype ``scale_dtype`` (or ``None`` when
        ``do_quant=False``).
    """
    impl_fn = get_impl_by_name("indexer.fused_indexer_q_rope_hadamard_quant", impl)

    if q.ndim != 3 or q.shape[-1] != _HEAD_DIM:
        raise ValueError(
            f"Expected q of shape [bs, n_heads, 128], got {tuple(q.shape)}"
        )
    if q.dtype != torch.bfloat16:
        raise ValueError(f"Expected q with dtype torch.bfloat16, got {q.dtype}")
    if (positions is None) != (cos_sin_cache is None):
        raise ValueError(
            "positions and cos_sin_cache must both be provided or both be None"
        )
    if positions is not None:
        if positions.ndim != 1 or positions.shape[0] != q.shape[0]:
            raise ValueError(
                f"Expected positions of shape [{q.shape[0]}], got {tuple(positions.shape)}"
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
        q,
        positions,
        cos_sin_cache,
        hadamard,
        is_neox_style=is_neox_style,
        do_quant=do_quant,
        dst_dtype=dst_dtype,
        scale_dtype=scale_dtype,
        hadamard_is_prepared=hadamard_is_prepared,
    )
