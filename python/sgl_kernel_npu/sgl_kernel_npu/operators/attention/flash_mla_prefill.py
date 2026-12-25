"""Ascend 950 FlashMLA sparse prefill and fused RoPE+attention+MXFP8 prefill operators."""

from typing import Optional

import torch
from torch.nn import functional as F

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_SPARSE_OP = "attention.flash_mla_sparse_prefill"
_FUSED_OP = "attention.fused_flash_mla_prefill"

_FLASH_HEAD_CHOICES = (64, 128)
_sparse_fn = None
_fused_fn = None
_sparse_native_fn = None
_fused_native_fn = None


def _normalize_indices(indices: torch.Tensor) -> torch.Tensor:
    if indices.ndim == 2:
        padding = (-int(indices.shape[1])) % 128
        if padding:
            indices = F.pad(indices, (0, padding), value=-1)
        return indices.unsqueeze(1).contiguous()
    if indices.ndim == 3 and indices.shape[1] == 1:
        padding = (-int(indices.shape[2])) % 128
        if padding:
            indices = F.pad(indices, (0, padding), value=-1)
        return indices if indices.is_contiguous() else indices.contiguous()
    raise ValueError(
        f"indices must be int32 [T, K] or [T, 1, K], got shape {tuple(indices.shape)}"
    )


def _pad_heads(
    q: torch.Tensor, sinks: Optional[torch.Tensor]
) -> tuple[torch.Tensor, Optional[torch.Tensor], int]:
    num_heads = int(q.shape[1])
    if num_heads in _FLASH_HEAD_CHOICES:
        return q, sinks, num_heads
    if num_heads > _FLASH_HEAD_CHOICES[-1]:
        raise ValueError(
            f"FlashMLA supports up to {_FLASH_HEAD_CHOICES[-1]} heads, got {num_heads}"
        )
    padded_heads = next(c for c in _FLASH_HEAD_CHOICES if c > num_heads)
    pad_n = padded_heads - num_heads
    q = torch.cat((q, q.new_zeros((q.shape[0], pad_n, q.shape[2]))), dim=1)
    if sinks is not None:
        sinks = torch.cat((sinks, sinks.new_zeros((pad_n,))), dim=0)
    return q, sinks, num_heads


@register_impl(_SPARSE_OP, "auto", supported_generations={Generation.ARCH35})
@register_impl(_SPARSE_OP, "flash_mla", supported_generations={Generation.ARCH35})
def _sparse_flash_mla_impl(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    *,
    softmax_scale: float,
    sinks: Optional[torch.Tensor] = None,
    topk_length: Optional[torch.Tensor] = None,
    head_dim_v: int = 512,
) -> torch.Tensor:
    if q.device.type != "npu":
        raise ValueError("flash_mla_sparse_prefill requires NPU tensors")
    global _sparse_fn
    if _sparse_fn is None:
        try:
            import flash_mla

            _sparse_fn = flash_mla.flash_mla_sparse_fwd
        except (ImportError, AttributeError) as exc:
            raise ImportError(
                "Install FlashMLA built for Ascend with flash_mla_sparse_fwd support"
            ) from exc

    q_padded, sinks_padded, orig_heads = _pad_heads(q, sinks)
    output, _, _ = _sparse_fn(
        q_padded,
        kv,
        indices,
        sm_scale=softmax_scale,
        attn_sink=sinks_padded,
        topk_length=topk_length,
        d_v=head_dim_v,
    )
    return output[:, :orig_heads]


@register_impl(_SPARSE_OP, "torch_native")
def _sparse_native_impl(*args, **kwargs):
    global _sparse_native_fn
    if _sparse_native_fn is None:
        from ...implementation.torch_native.attention.flash_mla_prefill import (
            flash_mla_sparse_prefill as _ref,
        )

        _sparse_native_fn = _ref
    return _sparse_native_fn(*args, **kwargs)


@register_operator(_SPARSE_OP)
def flash_mla_sparse_prefill(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    *,
    softmax_scale: float,
    sinks: Optional[torch.Tensor] = None,
    topk_length: Optional[torch.Tensor] = None,
    head_dim_v: int = 512,
    impl: str = "auto",
) -> torch.Tensor:
    """Sparse prefill attention over gathered BF16 KV via Ascend FlashMLA.

    Args:
        q: BF16 query tensor ``[T, H, 512]`` (already rotated).
        kv: Contiguous BF16 gathered KV tensor ``[S, 1, 512]``.
        indices: Int32 sparse indices ``[T, K]`` or ``[T, 1, K]``; ``< 0`` masked out.
        softmax_scale: Attention logit scale.
        sinks: Optional FP32 per-head sink logits ``[H]``.
        topk_length: Optional int32 valid prefix length per query row ``[T]``.
        head_dim_v: Value head dimension (default 512).
        impl: ``"auto"``, ``"flash_mla"``, or ``"torch_native"``.

    Returns:
        BF16 attention output ``[T, H, head_dim_v]``.
    """
    indices = _normalize_indices(indices)
    if topk_length is not None:
        topk_length = topk_length.reshape(-1)
        if topk_length.dtype != torch.int32:
            topk_length = topk_length.to(torch.int32)
    return get_impl_by_name(_SPARSE_OP, impl)(
        q,
        kv,
        indices,
        softmax_scale=softmax_scale,
        sinks=sinks,
        topk_length=topk_length,
        head_dim_v=head_dim_v,
    )


@register_impl(_FUSED_OP, "auto", supported_generations={Generation.ARCH35})
@register_impl(_FUSED_OP, "flash_mla", supported_generations={Generation.ARCH35})
def _fused_flash_mla_impl(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    *,
    softmax_scale: float,
    sinks: Optional[torch.Tensor] = None,
    topk_length: Optional[torch.Tensor] = None,
    dead_rows: Optional[torch.Tensor] = None,
    enable_q_norm: bool = False,
    rms_norm_eps: float = 0.0,
    n_wv_group: int = 8,
    head_dim_v: int = 512,
) -> tuple[torch.Tensor, torch.Tensor]:
    if q.device.type != "npu":
        raise ValueError("fused_flash_mla_prefill requires NPU tensors")
    global _fused_fn
    if _fused_fn is None:
        try:
            from flash_mla import fused_norm_rope_attn_rope_cast

            _fused_fn = fused_norm_rope_attn_rope_cast.prefill
        except (ImportError, AttributeError) as exc:
            raise ImportError(
                "Install FlashMLA built for Ascend with fused prefill support"
            ) from exc

    out_fp8, out_sf, max_logits, _ = _fused_fn(
        enable_q_norm=enable_q_norm,
        rms_norm_eps=rms_norm_eps,
        token_positions=positions,
        is_rope_neox_style=False,
        rope_dim=64,
        cos_sin_cache=cos_sin_cache,
        n_wv_group=n_wv_group,
        num_per_channels=32,
        use_tma_aligned_col_major_sf=True,
        round_sf=True,
        use_packed_ue8m0=True,
        q=q,
        kv=kv,
        indices=indices,
        sm_scale=softmax_scale,
        d_v=head_dim_v,
        attn_sink=sinks,
        topk_length=topk_length,
    )
    if dead_rows is not None:
        dead = (max_logits[:, 0] == -torch.inf) | dead_rows
        out_fp8.view(torch.int8).masked_fill_(dead[:, None, None], 0)
        out_sf.masked_fill_(dead[:, None, None], 0)
    return out_fp8, out_sf


@register_impl(_FUSED_OP, "torch_native")
def _fused_native_impl(*args, **kwargs):
    global _fused_native_fn
    if _fused_native_fn is None:
        from ...implementation.torch_native.attention.flash_mla_prefill import (
            fused_flash_mla_prefill as _ref,
        )

        _fused_native_fn = _ref
    return _fused_native_fn(*args, **kwargs)


@register_operator(_FUSED_OP)
def fused_flash_mla_prefill(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    *,
    softmax_scale: float,
    sinks: Optional[torch.Tensor] = None,
    topk_length: Optional[torch.Tensor] = None,
    dead_rows: Optional[torch.Tensor] = None,
    enable_q_norm: bool = False,
    rms_norm_eps: float = 0.0,
    n_wv_group: int = 8,
    head_dim_v: int = 512,
    impl: str = "auto",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Q-norm + Q-RoPE + sparse prefill + O-invRoPE + per-32 MXFP8 cast.

    Args:
        q: Raw BF16 query tensor ``[T, H, 512]`` (H in {64, 128}).
        kv: Contiguous BF16 gathered KV tensor ``[S, 1, 512]`` (already rotated).
        indices: Int32 sparse indices ``[T, K]`` or ``[T, 1, K]``.
        positions: Int32/Int64 token positions ``[T]`` or ``[T, 1]``.
        cos_sin_cache: FP32 RoPE cache ``[L, 64]`` (cos | sin).
        softmax_scale: Attention logit scale.
        sinks: Optional FP32 per-head sink logits ``[H]``.
        topk_length: Optional int32 valid prefix length ``[T]``.
        dead_rows: Optional bool mask ``[T]``; dead rows are zeroed in both outputs.
        enable_q_norm: Apply per-head RMSNorm to Q inside the kernel.
        rms_norm_eps: RMSNorm epsilon when ``enable_q_norm=True``.
        n_wv_group: Number of WV output projection groups dividing H.
        head_dim_v: Value head dimension (default 512).
        impl: ``"auto"``, ``"flash_mla"``, or ``"torch_native"``.

    Returns:
        ``(out_fp8, out_sf)`` where ``out_fp8`` is ``float8_e4m3fn``
        ``[T, n_wv_group, H * head_dim_v // n_wv_group]`` and ``out_sf`` is
        MN-major ``int16`` ``[T, n_wv_group, H * head_dim_v // n_wv_group // 64]``
        packing two UE8M0 scale bytes per int16.
    """
    indices = _normalize_indices(indices)
    pos = positions.reshape(-1)
    if pos.dtype != torch.int32:
        pos = pos.to(torch.int32)
    if topk_length is not None:
        topk_length = topk_length.reshape(-1)
        if topk_length.dtype != torch.int32:
            topk_length = topk_length.to(torch.int32)
    if dead_rows is not None:
        dead_rows = dead_rows.reshape(-1).to(torch.bool)
    return get_impl_by_name(_FUSED_OP, impl)(
        q,
        kv,
        indices,
        pos,
        cos_sin_cache,
        softmax_scale=softmax_scale,
        sinks=sinks,
        topk_length=topk_length,
        dead_rows=dead_rows,
        enable_q_norm=enable_q_norm,
        rms_norm_eps=rms_norm_eps,
        n_wv_group=n_wv_group,
        head_dim_v=head_dim_v,
    )
