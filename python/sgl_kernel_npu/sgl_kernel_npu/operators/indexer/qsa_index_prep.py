"""Public fused QSA indexer Q/K prep operators with Ascend 950 CCE backend."""

from __future__ import annotations

from typing import Optional

import torch

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator


def _cce_qsa_indexer_available() -> bool:
    return (
        hasattr(torch.ops, "cce")
        and hasattr(torch.ops.cce, "qsa_index_q_norm_rope_store")
        and hasattr(torch.ops.cce, "qsa_index_k_compress_store")
    )


def _apply_gemma_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    var = xf.pow(2).mean(dim=-1, keepdim=True)
    return (xf * torch.rsqrt(var + eps) * (weight.float() + 1.0)).to(x.dtype)


def _apply_mrope_torch(
    x: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    axis_map: torch.Tensor,
    positions_3: torch.Tensor,
    rotary_dim: int,
    is_neox_style: bool,
) -> torch.Tensor:
    """Reference MRoPE on x[N, H, D] with positions_3[N, 3]."""
    half = rotary_dim // 2
    axis = axis_map.long()
    pos_pair = positions_3[:, axis]  # [N, half]
    rows = cos_sin_cache.index_select(0, pos_pair.reshape(-1)).view(
        pos_pair.shape[0], half, rotary_dim
    )
    pair_idx = torch.arange(half, device=x.device)
    cos = rows[:, pair_idx, pair_idx].to(x.dtype).float()
    sin = rows[:, pair_idx, half + pair_idx].to(x.dtype).float()
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    rot = x[..., :rotary_dim].float()
    if is_neox_style:
        x0, x1 = rot[..., :half], rot[..., half:]
        o0 = x0 * cos - x1 * sin
        o1 = x1 * cos + x0 * sin
        rotated = torch.cat([o0, o1], dim=-1).to(x.dtype)
    else:
        x0, x1 = rot[..., 0::2], rot[..., 1::2]
        o0 = x0 * cos - x1 * sin
        o1 = x1 * cos + x0 * sin
        rotated = torch.stack([o0, o1], dim=-1).flatten(-2).to(x.dtype)
    if rotary_dim == x.shape[-1]:
        return rotated
    return torch.cat([rotated, x[..., rotary_dim:]], dim=-1)


@register_impl(
    "indexer.qsa_index_q_norm_rope_store",
    "cce",
    supported_generations={Generation.ARCH35},
)
@register_impl(
    "indexer.qsa_index_q_norm_rope_store",
    "auto",
    supported_generations={Generation.ARCH35},
)
def _q_norm_rope_store_cce(
    qk,
    positions,
    cos_sin_cache,
    axis_map,
    weight,
    cache_loc,
    key_state_buffer,
    rope_position_buffer,
    num_q_heads,
    rotary_dim,
    eps,
    is_neox_style,
    q_heads_padded=None,
    out_dtype=None,
):
    if q_heads_padded is None:
        q_heads_padded = num_q_heads
    if out_dtype is None:
        out_dtype = qk.dtype
    head_dim = weight.shape[0]
    if (
        _cce_qsa_indexer_available()
        and qk.device.type == "npu"
        and qk.dtype == torch.bfloat16
        and out_dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and key_state_buffer.dtype == torch.bfloat16
        and cos_sin_cache.dtype in (torch.float32, torch.bfloat16)
        and head_dim in (64, 128, 256)
        and 0 < rotary_dim <= head_dim
        and (rotary_dim % 2) == 0
    ):
        return torch.ops.cce.qsa_index_q_norm_rope_store(
            qk,
            positions,
            cos_sin_cache,
            axis_map,
            weight,
            cache_loc,
            key_state_buffer,
            rope_position_buffer,
            int(num_q_heads),
            int(rotary_dim),
            float(eps),
            bool(is_neox_style),
            int(q_heads_padded),
        )
    return _q_norm_rope_store_torch(
        qk,
        positions,
        cos_sin_cache,
        axis_map,
        weight,
        cache_loc,
        key_state_buffer,
        rope_position_buffer,
        num_q_heads,
        rotary_dim,
        eps,
        is_neox_style,
        q_heads_padded=q_heads_padded,
        out_dtype=out_dtype,
    )


@register_impl(
    "indexer.qsa_index_q_norm_rope_store",
    "auto",
    supported_generations={Generation.ARCH22},
)
@register_impl(
    "indexer.qsa_index_q_norm_rope_store",
    "torch_native",
    supported_generations={Generation.ARCH22, Generation.ARCH35},
)
def _q_norm_rope_store_torch(
    qk,
    positions,
    cos_sin_cache,
    axis_map,
    weight,
    cache_loc,
    key_state_buffer,
    rope_position_buffer,
    num_q_heads,
    rotary_dim,
    eps,
    is_neox_style,
    q_heads_padded=None,
    out_dtype=None,
):
    if q_heads_padded is None:
        q_heads_padded = num_q_heads
    if out_dtype is None:
        out_dtype = qk.dtype
    tokens = qk.shape[0]
    head_dim = weight.shape[0]
    if positions.ndim == 1:
        pos3 = positions.long().unsqueeze(1).expand(tokens, 3)
    elif positions.shape[0] == 1:
        pos3 = positions[0].long().unsqueeze(1).expand(tokens, 3)
    else:
        pos3 = positions.long().transpose(0, 1).contiguous()
    locs = cache_loc.long()
    key_state_buffer.index_copy_(0, locs, qk[:, num_q_heads * head_dim : (num_q_heads + 1) * head_dim].to(key_state_buffer.dtype))
    rope_position_buffer.index_copy_(0, locs, pos3)
    if q_heads_padded == 0:
        return torch.empty((tokens, 0, head_dim), dtype=out_dtype, device=qk.device)
    q_out = torch.zeros((tokens, q_heads_padded, head_dim), dtype=out_dtype, device=qk.device)
    if num_q_heads > 0 and tokens > 0:
        q_raw = qk[:, : num_q_heads * head_dim].reshape(tokens, num_q_heads, head_dim)
        q_norm = _apply_gemma_rmsnorm(q_raw, weight, eps)
        q_rot = _apply_mrope_torch(q_norm, cos_sin_cache, axis_map, pos3, rotary_dim, is_neox_style)
        q_out[:, :num_q_heads, :] = q_rot.to(out_dtype)
    return q_out


@register_operator("indexer.qsa_index_q_norm_rope_store")
def qsa_index_q_norm_rope_store(
    qk: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    axis_map: torch.Tensor,
    weight: torch.Tensor,
    cache_loc: torch.Tensor,
    key_state_buffer: torch.Tensor,
    rope_position_buffer: torch.Tensor,
    num_q_heads: int,
    rotary_dim: int,
    eps: float,
    is_neox_style: bool,
    q_heads_padded: Optional[int] = None,
    out_dtype: Optional[torch.dtype] = None,
    *,
    impl: str = "auto",
) -> torch.Tensor:
    """Fused QSA index-Q GemmaRMSNorm + MRoPE + raw-K/position ring store."""
    return get_impl_by_name("indexer.qsa_index_q_norm_rope_store", impl)(
        qk,
        positions,
        cos_sin_cache,
        axis_map,
        weight,
        cache_loc,
        key_state_buffer,
        rope_position_buffer,
        num_q_heads,
        rotary_dim,
        eps,
        is_neox_style,
        q_heads_padded=q_heads_padded,
        out_dtype=out_dtype,
    )


@register_impl(
    "indexer.qsa_index_k_compress_store",
    "cce",
    supported_generations={Generation.ARCH35},
)
@register_impl(
    "indexer.qsa_index_k_compress_store",
    "auto",
    supported_generations={Generation.ARCH35},
)
def _k_compress_store_cce(
    key_state_buffer,
    group_locs,
    rope_position_buffer,
    cos_sin_cache,
    axis_map,
    weight,
    write_locs,
    compressed_k_buffer,
    compress_ratio,
    rotary_dim,
    eps,
    is_neox_style,
):
    head_dim = weight.shape[0]
    if (
        _cce_qsa_indexer_available()
        and key_state_buffer.device.type == "npu"
        and key_state_buffer.dtype == torch.bfloat16
        and compressed_k_buffer.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and cos_sin_cache.dtype in (torch.float32, torch.bfloat16)
        and head_dim in (64, 128, 256)
        and 0 < compress_ratio <= 16
        and 0 < rotary_dim <= head_dim
        and (rotary_dim % 2) == 0
    ):
        torch.ops.cce.qsa_index_k_compress_store(
            key_state_buffer,
            group_locs,
            rope_position_buffer,
            cos_sin_cache,
            axis_map,
            weight,
            write_locs,
            compressed_k_buffer,
            int(compress_ratio),
            int(rotary_dim),
            float(eps),
            bool(is_neox_style),
        )
        return
    _k_compress_store_torch(
        key_state_buffer,
        group_locs,
        rope_position_buffer,
        cos_sin_cache,
        axis_map,
        weight,
        write_locs,
        compressed_k_buffer,
        compress_ratio,
        rotary_dim,
        eps,
        is_neox_style,
    )


@register_impl(
    "indexer.qsa_index_k_compress_store",
    "auto",
    supported_generations={Generation.ARCH22},
)
@register_impl(
    "indexer.qsa_index_k_compress_store",
    "torch_native",
    supported_generations={Generation.ARCH22, Generation.ARCH35},
)
def _k_compress_store_torch(
    key_state_buffer,
    group_locs,
    rope_position_buffer,
    cos_sin_cache,
    axis_map,
    weight,
    write_locs,
    compressed_k_buffer,
    compress_ratio,
    rotary_dim,
    eps,
    is_neox_style,
):
    if group_locs.shape[0] == 0:
        return
    gl = group_locs.long()
    pooled = key_state_buffer[gl].float().mean(dim=1).to(key_state_buffer.dtype)
    normed = _apply_gemma_rmsnorm(pooled, weight, eps).unsqueeze(1)
    pos3 = rope_position_buffer[gl[:, 0]]
    rotated = _apply_mrope_torch(normed, cos_sin_cache, axis_map, pos3, rotary_dim, is_neox_style).squeeze(1)
    compressed_k_buffer.index_copy_(0, write_locs.long(), rotated.to(compressed_k_buffer.dtype))


@register_operator("indexer.qsa_index_k_compress_store")
def qsa_index_k_compress_store(
    key_state_buffer: torch.Tensor,
    group_locs: torch.Tensor,
    rope_position_buffer: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    axis_map: torch.Tensor,
    weight: torch.Tensor,
    write_locs: torch.Tensor,
    compressed_k_buffer: torch.Tensor,
    compress_ratio: int,
    rotary_dim: int,
    eps: float,
    is_neox_style: bool,
    *,
    impl: str = "auto",
) -> None:
    """Fused QSA compressed-K mean + GemmaRMSNorm + MRoPE + cache store."""
    get_impl_by_name("indexer.qsa_index_k_compress_store", impl)(
        key_state_buffer,
        group_locs,
        rope_position_buffer,
        cos_sin_cache,
        axis_map,
        weight,
        write_locs,
        compressed_k_buffer,
        compress_ratio,
        rotary_dim,
        eps,
        is_neox_style,
    )
