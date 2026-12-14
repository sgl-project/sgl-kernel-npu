"""Independent PyTorch reference implementations for QSA indexer prep & slot mapping."""

from typing import Optional

import torch

__all__ = [
    "qsa_index_q_norm_rope_store",
    "qsa_index_k_compress_store",
    "qsa_logical_to_physical",
]


def _gemma_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv_rms * (1.0 + weight.float())).to(x.dtype)


def _apply_mrope(
    x: torch.Tensor,
    pos3: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    axis_map: torch.Tensor,
    rotary_dim: int,
    is_neox_style: bool,
) -> torch.Tensor:
    # x: [N, ..., D], pos3: [N, 3]
    half = rotary_dim // 2
    # p: [N, half]
    p = pos3.gather(1, axis_map.long().unsqueeze(0).expand(pos3.shape[0], -1))
    # gather cos & sin from cos_sin_cache [Cap, rotary_dim]
    pair_idx = torch.arange(half, device=x.device).unsqueeze(0)
    c = cos_sin_cache[p, pair_idx].to(x.dtype)
    s = cos_sin_cache[p, pair_idx + half].to(x.dtype)
    while c.ndim < x.ndim:
        c = c.unsqueeze(1)
        s = s.unsqueeze(1)
    x_rot = x[..., :rotary_dim]
    if is_neox_style:
        x0, x1 = x_rot[..., :half], x_rot[..., half:]
        o0 = x0 * c - x1 * s
        o1 = x1 * c + x0 * s
        rot = torch.cat([o0, o1], dim=-1)
    else:
        x0, x1 = x_rot[..., 0::2], x_rot[..., 1::2]
        o0 = x0 * c - x1 * s
        o1 = x1 * c + x0 * s
        rot = torch.stack([o0, o1], dim=-1).flatten(-2)
    if rotary_dim < x.shape[-1]:
        return torch.cat([rot, x[..., rotary_dim:]], dim=-1)
    return rot


def _validate_k_buffer(buf: torch.Tensor, name: str, head_dim: int) -> None:
    if buf.ndim != 2 or buf.shape[1] != head_dim:
        raise ValueError(
            f"{name} must have shape [slots, {head_dim}], got {tuple(buf.shape)}"
        )


def _validate_rope_position_buffer(
    rope_position_buffer: torch.Tensor, num_slots: int
) -> None:
    if rope_position_buffer.ndim != 2 or rope_position_buffer.shape != (num_slots, 3):
        raise ValueError(
            f"rope_position_buffer must have shape [{num_slots}, 3], "
            f"got {tuple(rope_position_buffer.shape)}"
        )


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
) -> torch.Tensor:
    num_tokens = qk.shape[0]
    head_dim = weight.shape[0]
    _validate_k_buffer(key_state_buffer, "key_state_buffer", head_dim)
    _validate_rope_position_buffer(rope_position_buffer, key_state_buffer.shape[0])
    if q_heads_padded is None:
        q_heads_padded = num_q_heads
    if out_dtype is None:
        out_dtype = qk.dtype
    if num_tokens == 0:
        return torch.empty(
            (0, q_heads_padded, head_dim), dtype=out_dtype, device=qk.device
        )
    if positions.ndim == 1:
        pos3 = positions.long().unsqueeze(1).expand(num_tokens, 3).contiguous()
    elif positions.shape[0] == 1:
        pos3 = positions[0].long().unsqueeze(1).expand(num_tokens, 3).contiguous()
    else:
        pos3 = positions[:3].long().transpose(0, 1).contiguous()

    loc = cache_loc.long()
    k_raw = qk[:, num_q_heads * head_dim : (num_q_heads + 1) * head_dim]
    key_state_buffer[loc] = k_raw.to(key_state_buffer.dtype)
    rope_position_buffer[loc] = pos3.to(rope_position_buffer.dtype)
    if num_q_heads == 0:
        return torch.empty((num_tokens, 0, head_dim), dtype=out_dtype, device=qk.device)

    q_raw = qk[:, : num_q_heads * head_dim].reshape(num_tokens, num_q_heads, head_dim)
    q_norm = _gemma_rmsnorm(q_raw, weight, eps)
    q_rot = _apply_mrope(
        q_norm, pos3, cos_sin_cache, axis_map, rotary_dim, is_neox_style
    )
    if q_heads_padded > num_q_heads:
        out = torch.zeros(
            (num_tokens, q_heads_padded, head_dim), dtype=out_dtype, device=qk.device
        )
        out[:, :num_q_heads, :] = q_rot.to(out_dtype)
        return out
    return q_rot.to(out_dtype)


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
) -> None:
    head_dim = weight.shape[0]
    _validate_k_buffer(key_state_buffer, "key_state_buffer", head_dim)
    _validate_k_buffer(compressed_k_buffer, "compressed_k_buffer", head_dim)
    _validate_rope_position_buffer(rope_position_buffer, key_state_buffer.shape[0])
    if group_locs.shape[0] == 0:
        return
    key_groups = key_state_buffer[group_locs.long()]
    pooled = key_groups.float().mean(dim=1).to(key_state_buffer.dtype)
    normed = _gemma_rmsnorm(pooled, weight, eps)
    pos3 = rope_position_buffer[group_locs[:, 0].long()]
    rotated = _apply_mrope(
        normed, pos3, cos_sin_cache, axis_map, rotary_dim, is_neox_style
    )
    compressed_k_buffer[write_locs.long()] = rotated.to(compressed_k_buffer.dtype)


def qsa_logical_to_physical(
    logical_indices: torch.Tensor,
    sequence_ids: torch.Tensor,
    sequence_lengths: torch.Tensor,
    table: torch.Tensor,
    row_req_pool_indices: Optional[torch.Tensor] = None,
    query_positions: Optional[torch.Tensor] = None,
    dense_prefix_limit: int = 0,
    block_compress_ratio: int = 1,
) -> torch.Tensor:
    del dense_prefix_limit
    ratio = int(block_compress_ratio)
    if ratio > 1:
        if query_positions is None:
            raise ValueError("block_compress_ratio > 1 requires query_positions")
        from sgl_kernel_npu.implementation.triton.indexer.qsa_expansion import (
            _expand_native,
        )

        rows, k_blk = logical_indices.shape
        row_lens = sequence_lengths.to(torch.int32).index_select(0, sequence_ids.long())
        logical_indices = _expand_native(
            logical_indices, query_positions[:rows], row_lens, ratio, k_blk * ratio
        )
    if logical_indices.numel() == 0:
        return torch.empty(
            logical_indices.shape, dtype=torch.int32, device=logical_indices.device
        )
    seq_ids = sequence_ids.long()
    row_lengths = sequence_lengths.to(torch.int32).index_select(0, seq_ids)
    valid = (logical_indices >= 0) & (logical_indices < row_lengths.unsqueeze(1))
    row_ids = (
        row_req_pool_indices.long().index_select(0, seq_ids)
        if row_req_pool_indices is not None
        else seq_ids
    )
    safe = logical_indices.clamp(min=0, max=table.shape[1] - 1).long()
    slots = table[row_ids[:, None], safe]
    return torch.where(valid, slots, torch.full_like(slots, -1)).to(torch.int32)
