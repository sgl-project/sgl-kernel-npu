"""Ascend FlashMLA decode with fused rotary embeddings and packed MXFP8 output."""

import torch
from torch.nn import functional as F

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_OP = "attention.fused_flash_mla_decode"
_flash_fn = None
_native_fn = None


@register_impl(_OP, "auto", supported_generations={Generation.ARCH35})
@register_impl(_OP, "flash_mla", supported_generations={Generation.ARCH35})
def _decode(
    q,
    k_cache,
    indices,
    topk_length,
    positions,
    cos_sin_cache,
    *,
    softmax_scale,
    sinks,
    extra_k_cache,
    extra_indices,
    extra_topk_length,
    live_rows,
    enable_q_norm,
    rms_norm_eps,
    n_wv_group,
):
    if q.device.type != "npu":
        raise ValueError("FlashMLA decode requires NPU tensors")
    global _flash_fn
    if _flash_fn is None:
        try:
            from flash_mla import fused_norm_rope_attn_rope_cast

            _flash_fn = fused_norm_rope_attn_rope_cast.decode
        except (ImportError, AttributeError) as exc:
            raise ImportError(
                "Install FlashMLA built for Ascend with fused decode support"
            ) from exc

    out_fp8, out_sf, lse = _flash_fn(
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
        k_cache=k_cache,
        indices_in_kvcache=indices,
        sm_scale=softmax_scale,
        d_v=512,
        attn_sink=sinks,
        topk_length=topk_length,
        extra_k_cache=extra_k_cache,
        extra_indices_in_kvcache=extra_indices,
        extra_topk_length=extra_topk_length,
    )
    # FlashMLA returns +inf LSE for rows with no valid KV across either pool.
    # One head is sufficient to detect these rows without scanning the indices.
    dead = lse[:, 0] == torch.inf
    if live_rows is not None:
        dead = dead | ~live_rows
    out_fp8.view(torch.int8).masked_fill_(dead[:, None, None], 0)
    out_sf.permute(1, 2, 0).masked_fill_(dead[None, None, :], 0)
    return out_fp8, out_sf


@register_impl(_OP, "torch_native")
def _reference(*args, **kwargs):
    global _native_fn
    if _native_fn is None:
        from ...implementation.torch_native.attention.fused_flash_mla_decode import (
            fused_flash_mla_decode,
        )

        _native_fn = fused_flash_mla_decode
    return _native_fn(*args, **kwargs)


def _check_pool(q, cache, indices, lengths, widths):
    rows = q.shape[0]
    if (
        cache.ndim != 4
        or cache.shape[1] <= 1
        or cache.shape[2] != 1
        or cache.shape[3] not in widths
        or not cache.numel()
        or cache.dtype not in (torch.uint8, torch.int8, torch.float8_e4m3fn)
        or cache.device != q.device
        or not cache.is_contiguous()
    ):
        raise ValueError(
            f"expected a contiguous paged cache [P,B,1,D] with D in {widths}"
        )
    if (
        indices.ndim not in (2, 3)
        or indices.shape[0] != rows
        or (indices.ndim == 3 and indices.shape[1] != 1)
        or not indices.shape[-1]
        or indices.dtype != torch.int32
        or indices.device != q.device
    ):
        raise ValueError("indices must be int32 [T,K] or [T,1,K] with K > 0")
    if (
        lengths.shape not in ((rows,), (rows, 1))
        or lengths.dtype != torch.int32
        or lengths.device != q.device
    ):
        raise ValueError("topk lengths must be int32 [T] or [T,1]")
    indices = indices.reshape(rows, -1).contiguous()
    # The Ascend kernel processes sparse candidates in tiles of 64.
    padding = (-indices.size(-1)) % 64
    if padding:
        indices = F.pad(indices, (0, padding), value=-1)
    return indices, lengths.reshape(rows).contiguous()


@register_operator(_OP)
def fused_flash_mla_decode(
    q,
    k_cache,
    indices,
    topk_length,
    positions,
    cos_sin_cache,
    *,
    softmax_scale,
    sinks=None,
    extra_k_cache=None,
    extra_indices=None,
    extra_topk_length=None,
    live_rows=None,
    enable_q_norm=False,
    rms_norm_eps=0.0,
    n_wv_group=8,
    impl="auto",
):
    """Decode BF16 queries against paged KV. Auto uses the Ascend FlashMLA wheel.

    q is unrotated [T,H,512]. Pass physical int32 indices [T,K], valid
    lengths [T], int32/int64 positions [T] or [T,1] and FP32 [max_pos,64]
    cos|sin. The optional second pool has independent indices and lengths.
    Returns grouped E4M3 values and MN-major packed int16 UE8M0 scales.

    k_cache is uint8/int8/E4M3 [P,B,1,528]. extra_k_cache also accepts
    288-byte FP4 rows. Both pools use int32 indices [T,K] or [T,1,K]
    and int32 topk_length [T] or [T,1] (extra_indices, extra_topk_length
    for the second pool). Each index buffer is padded to a multiple of 64
    with -1. sinks is optional FP32 [H]; live_rows is optional bool [T]
    or [T,1]. Empty rows and rows marked False in live_rows return zeros.
    softmax_scale is a float applied to QK. enable_q_norm (bool) enables
    per-head RMSNorm with float rms_norm_eps. n_wv_group (int) groups
    output heads. impl is auto, flash_mla or torch_native.
    """
    if (
        q.ndim != 3
        or q.dtype != torch.bfloat16
        or not q.shape[0]
        or q.shape[1] not in (64, 128)
        or q.shape[2] != 512
        or q.stride()[1:] != (512, 1)
    ):
        raise ValueError(
            "q must be BF16 [T,64 or 128,512], contiguous within each token"
        )
    rows, heads, _ = q.shape
    if n_wv_group <= 0 or heads % n_wv_group or (enable_q_norm and rms_norm_eps <= 0):
        raise ValueError(
            "n_wv_group must divide H and enabled Q norm requires positive epsilon"
        )
    if (
        positions.shape not in ((rows,), (rows, 1))
        or positions.dtype not in (torch.int32, torch.int64)
        or positions.device != q.device
    ):
        raise ValueError("positions must be int32 or int64 [T] or [T,1]")
    if (
        cos_sin_cache.ndim != 2
        or not cos_sin_cache.shape[0]
        or cos_sin_cache.shape[1] != 64
        or cos_sin_cache.dtype != torch.float32
        or cos_sin_cache.device != q.device
        or not cos_sin_cache.is_contiguous()
    ):
        raise ValueError("cos_sin_cache must be contiguous FP32 [max_pos,64]")
    if sinks is not None and (
        sinks.shape != (heads,)
        or sinks.dtype != torch.float32
        or sinks.device != q.device
        or not sinks.is_contiguous()
    ):
        raise ValueError("sinks must be contiguous FP32 [H]")
    indices, topk_length = _check_pool(q, k_cache, indices, topk_length, (528,))
    extra = (extra_k_cache, extra_indices, extra_topk_length)
    if any(x is not None for x in extra):
        if any(x is None for x in extra):
            raise ValueError("provide extra cache, indices and lengths together")
        extra_indices, extra_topk_length = _check_pool(q, *extra, (528, 288))
    if live_rows is not None and (
        live_rows.shape not in ((rows,), (rows, 1))
        or live_rows.device != q.device
        or live_rows.dtype != torch.bool
    ):
        raise ValueError("live_rows must be bool [T] or [T,1]")
    return get_impl_by_name(_OP, impl)(
        q,
        k_cache,
        indices,
        topk_length,
        positions.reshape(rows).to(torch.int32).contiguous(),
        cos_sin_cache,
        softmax_scale=softmax_scale,
        sinks=sinks,
        extra_k_cache=extra_k_cache,
        extra_indices=extra_indices,
        extra_topk_length=extra_topk_length,
        live_rows=None if live_rows is None else live_rows.reshape(rows),
        enable_q_norm=enable_q_norm,
        rms_norm_eps=rms_norm_eps,
        n_wv_group=n_wv_group,
    )
