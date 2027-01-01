"""Paged quantized KV cache loader with on-the-fly BF16 dequantization."""

from typing import Optional

import torch

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_OP = "mem_cache.load_paged_kv_cache"
_tl_fn = None
_native_fn = None


@register_impl(_OP, "auto", supported_generations={Generation.ARCH35})
@register_impl(_OP, "tilelang", supported_generations={Generation.ARCH35})
def _tilelang_impl(
    kv_cache: torch.Tensor,
    load_segments: torch.Tensor,
    total_k: int,
    out: Optional[torch.Tensor] = None,
    *,
    kv_format: str = "auto",
) -> torch.Tensor:
    global _tl_fn
    if _tl_fn is None:
        from ...implementation.tilelang.mem_cache.load_paged_kv_cache import (
            load_paged_kv_cache_tilelang,
        )

        _tl_fn = load_paged_kv_cache_tilelang
    return _tl_fn(kv_cache, load_segments, total_k, out=out, kv_format=kv_format)


@register_impl(_OP, "torch_native")
def _native_impl(
    kv_cache: torch.Tensor,
    load_segments: torch.Tensor,
    total_k: int,
    out: Optional[torch.Tensor] = None,
    *,
    kv_format: str = "auto",
) -> torch.Tensor:
    global _native_fn
    if _native_fn is None:
        from ...implementation.torch_native.mem_cache.load_paged_kv_cache import (
            load_paged_kv_cache as _ref,
        )

        _native_fn = _ref
    return _native_fn(kv_cache, load_segments, total_k, out=out, kv_format=kv_format)


@register_operator(_OP)
def load_paged_kv_cache(
    kv_cache: torch.Tensor,
    load_segments: torch.Tensor,
    total_k: int,
    out: Optional[torch.Tensor] = None,
    *,
    kv_format: str = "auto",
    impl: str = "auto",
) -> torch.Tensor:
    """Gather and dequantize paged V4.1 KV cache segments into BF16.

    Args:
        kv_cache: Paged quantized KV buffer ``[num_blocks, block_size, 1, bytes_per_token]``
            or ``[num_blocks, block_size, bytes_per_token]`` (uint8 or float8_e4m3fn).
        load_segments: Contiguous int32 ``[num_segments, 4]`` tensor where each row is
            ``[src_block_id, src_begin, src_end, dst_offset]``. ``src_block_id == -1``
            writes zeros into ``out[dst_offset : dst_offset + (src_end - src_begin)]``.
        total_k: Total logical output rows.
        out: Optional pre-allocated contiguous BF16 ``[total_k, 512]`` output tensor.
        kv_format: One of ``"auto"``, ``"mxfp8_bf16"`` (544B), ``"mxfp4_bf16"`` (320B),
            ``"mxfp8_ue8m0"`` (528B), or ``"mxfp4_e4m3"`` (288B).
        impl: Implementation name (``"auto"``, ``"tilelang"``, or ``"torch_native"``).

    Returns:
        Contiguous BF16 tensor of shape ``[total_k, 512]``.
    """
    if total_k < 0:
        raise ValueError(f"total_k must be non-negative, got {total_k}")
    if (
        load_segments.ndim != 2
        or load_segments.shape[1] != 4
        or load_segments.dtype != torch.int32
        or not load_segments.is_contiguous()
    ):
        raise ValueError(
            "load_segments must be contiguous int32 with shape [num_segments, 4]"
        )
    if kv_cache.ndim not in (3, 4):
        raise ValueError(
            f"kv_cache must have 3 or 4 dimensions, got shape {tuple(kv_cache.shape)}"
        )
    if kv_cache.ndim == 4 and kv_cache.shape[2] != 1:
        raise ValueError(
            f"kv_cache dim 2 must be 1 for MLA KV caches, got {kv_cache.shape[2]}"
        )
    if out is not None:
        if (
            out.ndim != 2
            or out.shape[0] != total_k
            or out.dtype != torch.bfloat16
            or not out.is_contiguous()
        ):
            raise ValueError(
                f"out must be contiguous bfloat16 with shape ({total_k}, D), "
                f"got {tuple(out.shape)} {out.dtype}"
            )
    return get_impl_by_name(_OP, impl)(
        kv_cache, load_segments, total_k, out=out, kv_format=kv_format
    )
