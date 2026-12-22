"""Ascend FlashMLA sparse prefill with fused rotary embeddings and MXFP8 output."""

import torch
from torch.nn import functional as F

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_OP = "attention.fused_flash_mla_prefill"
_flash_fn = None
_native_fn = None


@register_impl(_OP, "auto", supported_generations={Generation.ARCH35})
@register_impl(_OP, "flash_mla", supported_generations={Generation.ARCH35})
def _prefill(
    q,
    kv,
    indices,
    positions,
    cos_sin_cache,
    *,
    softmax_scale,
    sinks,
    topk_length,
    dead_rows,
    enable_q_norm,
    rms_norm_eps,
    n_wv_group,
):
    if q.device.type != "npu":
        raise ValueError("FlashMLA prefill requires NPU tensors")
    global _flash_fn
    if _flash_fn is None:
        try:
            from flash_mla import fused_norm_rope_attn_rope_cast

            _flash_fn = fused_norm_rope_attn_rope_cast.prefill
        except (ImportError, AttributeError) as exc:
            raise ImportError(
                "Install FlashMLA built for Ascend with fused prefill support"
            ) from exc

    out_fp8, out_sf, max_logits, _ = _flash_fn(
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
        d_v=512,
        attn_sink=sinks,
        topk_length=topk_length,
    )
    # Prefill may leave scale bytes undefined for all-masked rows. The
    # provider returns -inf max logits for these rows across all query heads.
    # Checking one head avoids scanning the full sparse-index buffer.
    dead = max_logits[:, 0] == -torch.inf
    if dead_rows is not None:
        dead = dead | dead_rows
    out_fp8.view(torch.int8).masked_fill_(dead[:, None, None], 0)
    out_sf.masked_fill_(dead[:, None, None], 0)
    return out_fp8, out_sf


@register_impl(_OP, "torch_native")
def _reference(*args, **kwargs):
    global _native_fn
    if _native_fn is None:
        from ...implementation.torch_native.attention.fused_flash_mla_prefill import (
            fused_flash_mla_prefill,
        )

        _native_fn = fused_flash_mla_prefill
    return _native_fn(*args, **kwargs)


@register_operator(_OP)
def fused_flash_mla_prefill(
    q,
    kv,
    indices,
    positions,
    cos_sin_cache,
    *,
    softmax_scale,
    sinks=None,
    topk_length=None,
    dead_rows=None,
    enable_q_norm=False,
    rms_norm_eps=0.0,
    n_wv_group=8,
    impl="auto",
):
    """Prefill with optional Q RMSNorm, Q/O RoPE and per-32 E4M3 quantization.

    q is raw BF16 [T,H,512], H=64 or 128, contiguous within each token.
    kv is contiguous BF16 [S,1,512], gathered and already rotated.
    indices is int32 [T,K] or [T,1,K]; out-of-range IDs are ignored.
    Optional int32 topk_length [T] or [T,1] limits attention to a prefix.
    positions is int32/int64 [T] or [T,1], cos_sin_cache FP32 [L,64] (cos|sin).
    sinks is optional FP32 [H]; dead_rows is optional bool [T] or [T,1].
    n_wv_group divides H. Returns grouped E4M3 values and MN-major int16
    scales, each packing two UE8M0 bytes. Empty and dead rows return zeros.
    impl selects auto (FlashMLA on arch35), flash_mla or torch_native.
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
        kv.ndim != 3
        or not kv.shape[0]
        or kv.shape[1:] != (1, 512)
        or kv.dtype != torch.bfloat16
        or kv.device != q.device
        or not kv.is_contiguous()
        or kv.stride(0) != 512
    ):
        raise ValueError("kv must be contiguous BF16 [S,1,512] on the query device")
    if (
        indices.ndim not in (2, 3)
        or indices.shape[0] != rows
        or (indices.ndim == 3 and indices.shape[1] != 1)
        or not indices.shape[-1]
        or indices.dtype != torch.int32
        or indices.device != q.device
    ):
        raise ValueError("indices must be int32 [T,K] or [T,1,K] with K > 0")
    if topk_length is not None and (
        topk_length.shape not in ((rows,), (rows, 1))
        or topk_length.dtype != torch.int32
        or topk_length.device != q.device
    ):
        raise ValueError("topk_length must be int32 [T] or [T,1]")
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
        raise ValueError("cos_sin_cache must be contiguous FP32 [L,64]")
    if sinks is not None and (
        sinks.shape != (heads,)
        or sinks.dtype != torch.float32
        or sinks.device != q.device
        or not sinks.is_contiguous()
    ):
        raise ValueError("sinks must be contiguous FP32 [H]")
    if dead_rows is not None and (
        dead_rows.shape not in ((rows,), (rows, 1))
        or dead_rows.dtype != torch.bool
        or dead_rows.device != q.device
    ):
        raise ValueError("dead_rows must be bool [T] or [T,1]")

    indices = indices.reshape(rows, 1, -1).contiguous()
    # The fused Ascend kernel processes sparse candidates in tiles of 64.
    padding = (-indices.size(-1)) % 64
    if padding:
        indices = F.pad(indices, (0, padding), value=-1)
    return get_impl_by_name(_OP, impl)(
        q,
        kv,
        indices,
        positions.reshape(rows).to(torch.int32).contiguous(),
        cos_sin_cache,
        softmax_scale=softmax_scale,
        sinks=sinks,
        topk_length=(
            None if topk_length is None else topk_length.reshape(rows).contiguous()
        ),
        dead_rows=None if dead_rows is None else dead_rows.reshape(rows),
        enable_q_norm=enable_q_norm,
        rms_norm_eps=rms_norm_eps,
        n_wv_group=n_wv_group,
    )
