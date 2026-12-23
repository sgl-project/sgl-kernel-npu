# SPDX-License-Identifier: Apache-2.0
"""Independent PyTorch reference implementations for Muse Glimmer / DFlash operators."""

from __future__ import annotations

from typing import Optional, Tuple

import torch


def _apply_neox_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    half = x.shape[-1] // 2
    x0 = x[..., :half]
    x1 = x[..., half:]
    return torch.cat((x0 * cos - x1 * sin, x0 * sin + x1 * cos), dim=-1)


def _rmsnorm_f32(
    x: torch.Tensor, eps: float, weight: Optional[torch.Tensor] = None
) -> torch.Tensor:
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    if weight is not None:
        y = y * weight.float()
    return y


def _mx_quant_rowwise(y_f32: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """OCP MXFP8 rowwise quantization (block size 32) matching the TileLang kernel."""
    rows, hidden_dim = y_f32.shape
    blocks = y_f32.reshape(rows, hidden_dim // 32, 32)
    amax = blocks.abs().amax(dim=-1)
    exp = ((amax.view(torch.int32) >> 23) - 8).clamp(min=0, max=254)
    inv_scale = ((254 - exp) << 23).view(torch.float32)
    scaled = (blocks * inv_scale.unsqueeze(-1)).clamp(-448.0, 448.0)
    qx = scaled.to(torch.float8_e4m3fn).reshape(rows, hidden_dim).contiguous()
    xs = exp.to(torch.uint8).reshape(rows, hidden_dim // 64, 2).contiguous()
    return qx, xs


def fused_split_qkv_qknorm_rope_kvcache(
    qkv: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    kv_loc: torch.Tensor,
    positions: Optional[torch.Tensor] = None,
    cos_sin_cache: Optional[torch.Tensor] = None,
    q_chunks: Optional[int] = None,
) -> torch.Tensor:
    """Reference QKV split + weightless QK-RMSNorm + optional NeoX RoPE + KV cache scatter."""
    del q_chunks
    rows = qkv.shape[0]
    q_size = num_q_heads * head_dim
    kv_size = num_kv_heads * head_dim
    if rows == 0:
        return torch.empty((0, q_size), dtype=qkv.dtype, device=qkv.device)
    q = _rmsnorm_f32(qkv[:, :q_size].reshape(rows, num_q_heads, head_dim), eps)
    k = _rmsnorm_f32(
        qkv[:, q_size : q_size + kv_size].reshape(rows, num_kv_heads, head_dim), eps
    )
    v = qkv[:, q_size + kv_size : q_size + 2 * kv_size]
    if positions is not None and cos_sin_cache is not None:
        half = head_dim // 2
        cs = cos_sin_cache[positions.reshape(-1).long()].float()
        cos = cs[:, :half].unsqueeze(1)
        sin = cs[:, half:].unsqueeze(1)
        q = _apply_neox_rope(q, cos, sin)
        k = _apply_neox_rope(k, cos, sin)
    q_out = q.to(torch.bfloat16).reshape(rows, q_size).contiguous()
    k_out = k.to(torch.bfloat16).reshape(rows, kv_size)
    loc = kv_loc.reshape(-1).long()
    valid = loc >= 0
    if valid.any():
        slots = loc[valid]
        k_cache.view(-1, kv_size)[slots] = k_out[valid]
        v_cache.view(-1, kv_size)[slots] = v[valid]
    return q_out


def fused_split_qkv_qknorm_rope(
    qkv: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
    positions: Optional[torch.Tensor] = None,
    cos_sin_cache: Optional[torch.Tensor] = None,
    q_chunks: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference QKV split + weightless QK-RMSNorm + optional NeoX RoPE -> (Q, K, V)."""
    del q_chunks
    rows = qkv.shape[0]
    q_size = num_q_heads * head_dim
    kv_size = num_kv_heads * head_dim
    if rows == 0:
        return (
            torch.empty((0, q_size), dtype=qkv.dtype, device=qkv.device),
            torch.empty((0, kv_size), dtype=qkv.dtype, device=qkv.device),
            torch.empty((0, kv_size), dtype=qkv.dtype, device=qkv.device),
        )
    q = _rmsnorm_f32(qkv[:, :q_size].reshape(rows, num_q_heads, head_dim), eps)
    k = _rmsnorm_f32(
        qkv[:, q_size : q_size + kv_size].reshape(rows, num_kv_heads, head_dim), eps
    )
    v = qkv[:, q_size + kv_size : q_size + 2 * kv_size].contiguous()
    if positions is not None and cos_sin_cache is not None:
        half = head_dim // 2
        cs = cos_sin_cache[positions.reshape(-1).long()].float()
        cos = cs[:, :half].unsqueeze(1)
        sin = cs[:, half:].unsqueeze(1)
        q = _apply_neox_rope(q, cos, sin)
        k = _apply_neox_rope(k, cos, sin)
    return (
        q.to(torch.bfloat16).reshape(rows, q_size).contiguous(),
        k.to(torch.bfloat16).reshape(rows, kv_size).contiguous(),
        v,
    )


def fused_sigmoid_mul_mx_quant(
    x: torch.Tensor,
    gate_src: torch.Tensor,
    gate_offset: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Reference ``mx_quant(x * sigmoid(gate_src[:, gate_offset:gate_offset+D]))``."""
    rows, hidden_dim = x.shape
    if rows == 0:
        return (
            torch.empty((0, hidden_dim), dtype=torch.float8_e4m3fn, device=x.device),
            torch.empty((0, hidden_dim // 64, 2), dtype=torch.uint8, device=x.device),
        )
    gate = gate_src[:, gate_offset : gate_offset + hidden_dim].float()
    y = x.float() * torch.sigmoid(gate)
    return _mx_quant_rowwise(y)


def fused_postnorm_add_prenorm_mxquant(
    delta: torch.Tensor,
    residual: torch.Tensor,
    w_post: torch.Tensor,
    w_pre: torch.Tensor,
    eps_post: float,
    eps_pre: float,
) -> Tuple[Tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Reference ``res_new = bf16(res + rmsnorm(delta, w_post))`` + ``mx_quant(rmsnorm(res_new, w_pre))``."""
    rows, hidden_dim = delta.shape
    if rows == 0:
        return (
            (
                torch.empty(
                    (0, hidden_dim), dtype=torch.float8_e4m3fn, device=delta.device
                ),
                torch.empty(
                    (0, hidden_dim // 64, 2), dtype=torch.uint8, device=delta.device
                ),
            ),
            torch.empty_like(residual),
        )
    d_norm = _rmsnorm_f32(delta, eps_post, w_post)
    res_out = (residual.float() + d_norm).to(torch.bfloat16).contiguous()
    pre_norm = _rmsnorm_f32(res_out, eps_pre, w_pre)
    qx, xs = _mx_quant_rowwise(pre_norm)
    return (qx, xs), res_out


def _dflash_grouped_conv_f32(
    hidden_states: torch.Tensor,
    coef_all: torch.Tensor,
    base: torch.Tensor,
    side_off: int,
    block_size: int,
    group_size: int,
    taps: int,
) -> torch.Tensor:
    if taps != 2:
        raise ValueError(f"Unsupported taps={taps}; expected 2")
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    rows = hidden_states.shape[0]
    c0 = (
        base[0].float().unsqueeze(0)
        + coef_all[:, side_off, :].repeat_interleave(group_size, dim=-1).float()
    )
    y = c0 * hidden_states.float()
    if rows > 1:
        pos_blk = torch.arange(rows, device=hidden_states.device) % block_size
        has_prev = pos_blk >= 1
        if has_prev.any():
            c1 = (
                base[1].float().unsqueeze(0)
                + coef_all[:, side_off + 1, :]
                .repeat_interleave(group_size, dim=-1)
                .float()
            )
            prev = torch.roll(hidden_states, shifts=1, dims=0).float()
            y = torch.where(has_prev.unsqueeze(-1), y + c1 * prev, y)
    return y


def tilelang_dflash_grouped_conv(
    hidden_states: torch.Tensor,
    coef_all: torch.Tensor,
    base: torch.Tensor,
    side: int,
    block_size: int,
    group_size: int,
    taps: int,
) -> torch.Tensor:
    """Reference 2-tap grouped conv reading ``coef_all [R, 4, G]``."""
    if hidden_states.shape[0] == 0:
        return torch.empty_like(hidden_states)
    y = _dflash_grouped_conv_f32(
        hidden_states, coef_all, base, int(side) * 2, block_size, group_size, taps
    )
    return y.to(torch.bfloat16).contiguous()


def fused_scale_softcap_to_fp32(
    logits: torch.Tensor,
    valid_vocab: int,
    logit_scale: Optional[float],
    softcap: float,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Reference BF16-rounded logit scale + FP32 tanh softcap.

    Preserves exact BF16 rounding of ``apply_logit_scale`` before FP32 cast and
    softcapping: ``cap * tanh(bf16(fp32(logits[:, :valid_vocab]) * scale).float() / cap)``.
    """
    if softcap <= 0:
        raise ValueError(f"softcap must be positive, got {softcap}")
    x = logits[:, :valid_vocab]
    scale = 1.0 if logit_scale is None else float(logit_scale)
    if scale != 1.0:
        x = (x.float() * scale).to(torch.bfloat16)
    cap = float(softcap)
    res = cap * torch.tanh(x.float() / cap)
    if out is not None:
        out.copy_(res)
        return out
    return res.contiguous()


def fused_bf16_argmax(
    logits: torch.Tensor,
    valid_vocab: int,
    logit_scale: Optional[float] = None,
    softcap: Optional[float] = None,
) -> torch.Tensor:
    """Reference BF16 row argmax preserving BF16 logit scale rounding and optional softcap."""
    x = logits[:, :valid_vocab]
    scale = 1.0 if logit_scale is None else float(logit_scale)
    if scale != 1.0:
        x = (x.float() * scale).to(torch.bfloat16)
    xf = x.float()
    if softcap is not None and float(softcap) > 0:
        cap = float(softcap)
        xf = cap * torch.tanh(xf / cap)
    return xf.argmax(dim=-1).long()


def fused_bf16_topk16(
    logits: torch.Tensor,
    k: int,
    valid_vocab: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Reference NaN-safe BF16 exact top-k over ``logits[:, :valid_vocab]`` -> ``(vals_bf16, ids_int32)``."""
    x = logits[:, :valid_vocab].float()
    x = torch.where(torch.isnan(x), torch.full_like(x, float("-inf")), x)
    sorted_vals, sorted_ids = torch.sort(x, dim=-1, descending=True, stable=True)
    vals = sorted_vals[:, :k].to(torch.bfloat16).contiguous()
    ids = sorted_ids[:, :k].to(torch.int32).contiguous()
    return vals, ids


def fused_draft_split_qkv_qknorm_rope(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference draft QKV split + weighted QK-RMSNorm + NeoX RoPE -> (Q, K, V)."""
    rows = qkv.shape[0]
    q_size = num_q_heads * head_dim
    kv_size = num_kv_heads * head_dim
    if rows == 0:
        return (
            torch.empty((0, q_size), dtype=qkv.dtype, device=qkv.device),
            torch.empty((0, kv_size), dtype=qkv.dtype, device=qkv.device),
            torch.empty((0, kv_size), dtype=qkv.dtype, device=qkv.device),
        )
    q = _rmsnorm_f32(
        qkv[:, :q_size].reshape(rows, num_q_heads, head_dim), eps, q_weight
    )
    k = _rmsnorm_f32(
        qkv[:, q_size : q_size + kv_size].reshape(rows, num_kv_heads, head_dim),
        eps,
        k_weight,
    )
    v = qkv[:, q_size + kv_size : q_size + 2 * kv_size].contiguous()
    half = head_dim // 2
    cs = cos_sin_cache[positions.reshape(-1).long()].float()
    cos = cs[:, :half].unsqueeze(1)
    sin = cs[:, half:].unsqueeze(1)
    q = _apply_neox_rope(q, cos, sin)
    k = _apply_neox_rope(k, cos, sin)
    return (
        q.to(torch.bfloat16).reshape(rows, q_size).contiguous(),
        k.to(torch.bfloat16).reshape(rows, kv_size).contiguous(),
        v,
    )


def fused_draft_split_qkv_qknorm_rope_kvcache(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    kv_loc: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
) -> torch.Tensor:
    """Reference draft QKV split + weighted QK-RMSNorm + NeoX RoPE + KV cache scatter."""
    q_out, k_out, v_out = fused_draft_split_qkv_qknorm_rope(
        qkv,
        positions,
        cos_sin_cache,
        q_weight,
        k_weight,
        num_q_heads,
        num_kv_heads,
        head_dim,
        eps,
    )
    if qkv.shape[0] == 0:
        return q_out
    kv_size = num_kv_heads * head_dim
    loc = kv_loc.reshape(-1).long()
    valid = loc >= 0
    if valid.any():
        slots = loc[valid]
        k_cache.view(-1, kv_size)[slots] = k_out[valid]
        v_cache.view(-1, kv_size)[slots] = v_out[valid]
    return q_out


def fused_dflash_conv_finish_add_rmsnorm(
    hidden_states: torch.Tensor,
    coef_all: torch.Tensor,
    base: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    block_size: int,
    group_size: int,
    taps: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Reference DFlash grouped-conv finish (side=1) + residual add + RMSNorm."""
    if hidden_states.shape[0] == 0:
        return torch.empty_like(hidden_states), torch.empty_like(hidden_states)
    conv_f32 = _dflash_grouped_conv_f32(
        hidden_states, coef_all, base, 2, block_size, group_size, taps
    )
    res_out = (residual.float() + conv_f32).to(torch.bfloat16).contiguous()
    norm_out = _rmsnorm_f32(res_out, eps, norm_weight).to(torch.bfloat16).contiguous()
    return norm_out, res_out


def fused_draft_kv_knorm_rope_store(
    kv_all: torch.Tensor,
    col_offset: int,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    k_weight: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cache_loc: torch.Tensor,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
    commit_lens: Optional[torch.Tensor] = None,
    block_size: int = 0,
) -> bool:
    """Reference draft KV slice + weighted K-RMSNorm + NeoX RoPE + direct KV store."""
    rows, total_cols = kv_all.shape
    kv_size = num_kv_heads * head_dim
    if rows == 0 or col_offset < 0 or col_offset + 2 * kv_size > total_cols:
        return False
    if commit_lens is not None:
        if (
            block_size <= 0
            or commit_lens.ndim != 1
            or rows != commit_lens.numel() * block_size
        ):
            return False
    loc = cache_loc.reshape(-1).long()
    do_write = loc > 0
    if commit_lens is not None:
        row_idx = torch.arange(rows, device=kv_all.device)
        req = row_idx // block_size
        within = row_idx % block_size
        do_write = do_write & (within < commit_lens[req].long())
    if do_write.any():
        k_in = kv_all[do_write, col_offset : col_offset + kv_size].reshape(
            -1, num_kv_heads, head_dim
        )
        v_in = kv_all[do_write, col_offset + kv_size : col_offset + 2 * kv_size]
        k = _rmsnorm_f32(k_in, eps, k_weight)
        half = head_dim // 2
        pos = positions.reshape(-1)[do_write].long()
        cs = cos_sin_cache[pos].float()
        cos = cs[:, :half].unsqueeze(1)
        sin = cs[:, half:].unsqueeze(1)
        k_out = _apply_neox_rope(k, cos, sin).to(torch.bfloat16).reshape(-1, kv_size)
        slots = loc[do_write]
        k_cache.view(-1, kv_size)[slots] = k_out
        v_cache.view(-1, kv_size)[slots] = v_in
    return True


def fused_draft_kv_knorm_rope_store_all_layers(
    kv_all: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    k_weights_stacked: torch.Tensor,
    k_caches: list[torch.Tensor],
    v_caches: list[torch.Tensor],
    cache_loc: torch.Tensor,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
    commit_lens: Optional[torch.Tensor] = None,
    block_size: int = 0,
) -> bool:
    """Reference fused multi-layer draft KV slice + K-RMSNorm + NeoX RoPE + KV store."""
    num_layers = len(k_caches)
    if (
        num_layers == 0
        or len(v_caches) != num_layers
        or k_weights_stacked.ndim != 2
        or k_weights_stacked.shape[0] != num_layers
    ):
        return False
    kv_size = num_kv_heads * head_dim
    if kv_all.ndim != 2 or kv_all.shape[1] < num_layers * 2 * kv_size:
        return False
    for layer_idx in range(num_layers):
        ok = fused_draft_kv_knorm_rope_store(
            kv_all,
            layer_idx * 2 * kv_size,
            positions,
            cos_sin_cache,
            k_weights_stacked[layer_idx],
            k_caches[layer_idx],
            v_caches[layer_idx],
            cache_loc,
            num_kv_heads,
            head_dim,
            eps,
            commit_lens=commit_lens,
            block_size=block_size,
        )
        if not ok:
            return False
    return True


def fused_dflash_selector_walk_and_confidence(
    *,
    predecessor_codebook: torch.Tensor,
    successor_codebook: torch.Tensor,
    hidden_proj: torch.Tensor,
    candidate_ids: torch.Tensor,
    unary_logits: torch.Tensor,
    anchor_token_ids: torch.Tensor,
    uniforms: torch.Tensor,
    temperatures: torch.Tensor,
    greedy_mask: torch.Tensor,
    tokens_out: torch.Tensor,
    candidate_out: torch.Tensor,
    q_out: torch.Tensor,
    slope: Optional[torch.Tensor] = None,
    intercepts: Optional[torch.Tensor] = None,
    features_out: Optional[torch.Tensor] = None,
    confidence_out: Optional[torch.Tensor] = None,
) -> bool:
    """Reference on-the-fly single-path CandidateSelector walk + acceptance prediction."""
    if hidden_proj.ndim != 3 or candidate_ids.ndim != 3 or unary_logits.ndim != 3:
        return False
    bs, active_gamma, _ = hidden_proj.shape
    top_k = int(candidate_ids.shape[2])
    gamma_max = int(candidate_out.shape[1])
    vocab_size = int(predecessor_codebook.shape[0])
    if bs == 0 or active_gamma <= 0 or active_gamma > gamma_max:
        return False

    with_conf = (
        slope is not None
        and intercepts is not None
        and features_out is not None
        and confidence_out is not None
    )
    slope_val = float(slope.reshape(-1)[0].item()) if with_conf else 0.0
    prev_tok = anchor_token_ids.reshape(bs).long().clamp(0, vocab_size - 1)
    temps_f = temperatures.reshape(bs).float()
    greedy_b = greedy_mask.reshape(bs).bool()
    inv_temps = torch.where(
        greedy_b,
        torch.ones_like(temps_f),
        1.0 / temps_f.clamp_min(1e-5),
    )

    for e in range(active_gamma):
        pred_vec = predecessor_codebook[prev_tok].float()
        h_e = hidden_proj[:, e, :].float()
        ah = (pred_vec * h_e).to(torch.bfloat16).float()
        cids_e = candidate_ids[:, e, :].long()
        succ = successor_codebook[cids_e.clamp(0, vocab_size - 1)].float()
        dots = (
            torch.einsum("br,bkr->bk", ah, succ).to(torch.bfloat16).float()
        )
        scores = unary_logits[:, e, :].float() + dots
        sc = scores * inv_temps.unsqueeze(-1)
        mx, top_idx = sc.max(dim=-1)
        ex = torch.exp(sc - mx.unsqueeze(-1))
        probs = ex / ex.sum(dim=-1, keepdim=True)

        if with_conf:
            mask_top = torch.arange(top_k, device=sc.device).unsqueeze(
                0
            ) == top_idx.unsqueeze(1)
            rest = ex.masked_fill(mask_top, 0.0).sum(dim=-1)
            feat = torch.where(
                rest > 0.0,
                (-torch.log(rest.clamp_min(1e-38))).clamp(-40.0, 40.0),
                torch.full_like(rest, 40.0),
            )
            inter_e = intercepts[e].float()
            conf = torch.sigmoid(feat * slope_val + inter_e)
            features_out[:bs, e] = feat
            confidence_out[:bs, e] = conf

        cdf = torch.cumsum(probs, dim=-1)
        u_e = uniforms[:bs, e].float().unsqueeze(-1)
        sampled_idx = (u_e >= cdf).sum(dim=-1).clamp(max=top_k - 1)
        chosen = torch.where(greedy_b, top_idx, sampled_idx)
        chosen_tok = cids_e.gather(1, chosen.unsqueeze(-1)).squeeze(-1)

        one_hot = torch.zeros_like(probs)
        one_hot.scatter_(1, chosen.unsqueeze(-1), 1.0)
        q_row = torch.where(greedy_b.unsqueeze(-1), one_hot, probs)

        tokens_out[:bs, e] = chosen_tok
        candidate_out[:bs, e, :top_k] = cids_e
        q_out[:bs, e, :top_k] = q_row
        prev_tok = chosen_tok.clamp(0, vocab_size - 1)

    if active_gamma < gamma_max:
        candidate_out[:bs, active_gamma:gamma_max, :top_k] = 0
        q_out[:bs, active_gamma:gamma_max, :top_k] = 0.0
        if with_conf:
            features_out[:bs, active_gamma:gamma_max] = 0.0
            confidence_out[:bs, active_gamma:gamma_max] = 0.0
    return True


def fused_bf16_softcap_lse(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    valid_vocab: int,
    logit_scale: Optional[float] = None,
    softcap: Optional[float] = None,
    row_max: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Reference streaming ``logsumexp(softcap(logits * scale) / temp)`` on BF16."""
    del row_max
    rows = logits.shape[0]
    if rows == 0:
        return torch.empty((0,), dtype=torch.float32, device=logits.device)
    scale = 1.0 if logit_scale is None else float(logit_scale)
    x = logits[:, :valid_vocab].float()
    if scale != 1.0:
        x = x * scale
    if softcap is not None and float(softcap) > 0.0:
        cap = float(softcap)
        x = cap * torch.tanh(x / cap)
    temps = temperatures.reshape(rows).to(device=logits.device, dtype=torch.float32)
    return torch.logsumexp(x / temps.clamp_min(1e-5).unsqueeze(1), dim=-1).contiguous()


def fused_dflash_sparse_chain_accept(
    *,
    topk_vals: torch.Tensor,
    topk_ids: torch.Tensor,
    full_lse: Optional[torch.Tensor],
    candidates: torch.Tensor,
    candidate_ids: torch.Tensor,
    q_rows: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    min_ps: torch.Tensor,
    coins: torch.Tensor,
    coins_final: torch.Tensor,
    starts: torch.Tensor,
    vlens: torch.Tensor,
    compact_mode: bool,
    need_top_p: bool,
    need_min_p: bool,
    logit_scale: Optional[float] = None,
    softcap: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference sparse chain rejection sampling + residual bonus on top-K rows."""
    bs = int(candidates.shape[0])
    active_gamma = int(candidate_ids.shape[1])
    k_ext = int(topk_vals.shape[1])
    device = topk_vals.device
    scale = 1.0 if logit_scale is None else float(logit_scale)
    use_softcap = softcap is not None and float(softcap) > 0.0
    cap_f = float(softcap) if use_softcap else 1.0

    num_correct = torch.zeros((bs,), dtype=torch.int32, device=device)
    bonus_out = torch.zeros((bs,), dtype=torch.int64, device=device)
    cap_trim = torch.zeros((bs,), dtype=torch.int32, device=device)

    def _row_probs(row_idx: int, req_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        vals = topk_vals[row_idx].float()
        if scale != 1.0:
            vals = vals * scale
        if use_softcap:
            vals = cap_f * torch.tanh(vals / cap_f)
        t = float(temperatures.reshape(bs)[req_idx].float().clamp_min(1e-5).item())
        scaled = vals / t
        tk = max(1, min(int(top_ks.reshape(bs)[req_idx].item()), k_ext))
        ranks = torch.arange(k_ext, device=device)
        scaled = scaled.masked_fill(ranks >= tk, float("-inf"))
        probs = torch.softmax(scaled, dim=-1)
        if need_top_p:
            tk_lse = torch.logsumexp(scaled, dim=-1)
            f_lse = (
                full_lse.reshape(-1)[row_idx].float()
                if full_lse is not None
                else tk_lse
            )
            mass = torch.exp((tk_lse - f_lse).clamp(max=0.0)).clamp(min=1e-30, max=1.0)
            adj_p = min(float(top_ps.reshape(bs)[req_idx].item()) / float(mass.item()), 1.0)
            cs = torch.cumsum(probs, dim=-1)
            probs = probs.masked_fill((cs - probs) > adj_p, 0.0)
            probs = probs / probs.sum().clamp_min(1e-30)
        if need_min_p:
            mp = float(min_ps.reshape(bs)[req_idx].item())
            if mp > 0.0:
                thresh = probs.max() * mp
                probs = probs.masked_fill(probs < thresh, 0.0)
                probs = probs / probs.sum().clamp_min(1e-30)
        return probs, topk_ids[row_idx].long()

    for b in range(bs):
        st = int(starts.reshape(bs)[b].item())
        vl = int(vlens.reshape(bs)[b].item())
        limit = min(vl - 1, active_gamma) if compact_mode else active_gamma
        c_len = 0
        rejected = False
        for s in range(max(limit, 0)):
            probs, tids = _row_probs(st + s, b)
            dt = int(candidates[b, s + 1].item())
            p_d = float(probs[tids == dt].sum().item())
            q_d = float(q_rows[b, s][candidate_ids[b, s] == dt].sum().item())
            if 0.0 < q_d <= 1.0 and float(coins[b, s].item()) * q_d < p_d:
                c_len += 1
            else:
                rejected = True
                break
        if (not compact_mode) and c_len > vl - 1:
            cap_trim[b] = c_len - (vl - 1)
            c_len = vl - 1
            num_correct[b] = c_len
            bonus_out[b] = candidates[b, c_len + 1]
            continue
        num_correct[b] = c_len
        probs, tids = _row_probs(st + c_len, b)
        if rejected:
            q_sel_ids = candidate_ids[b, c_len].long()
            q_sel_vals = q_rows[b, c_len].float()
            q_aligned = torch.zeros_like(probs)
            for j in range(k_ext):
                q_aligned[j] = q_sel_vals[q_sel_ids == tids[j]].sum()
            res = (probs - q_aligned).clamp_min(0.0)
            if float(res.sum().item()) > 0.0:
                probs = res
        total = float(probs.sum().item())
        target_u = float(coins_final.reshape(bs)[b].item()) * total
        cs = torch.cumsum(probs, dim=-1)
        idx = int(torch.searchsorted(cs, torch.tensor(target_u, device=device), right=True).clamp(max=k_ext - 1).item())
        bonus_out[b] = tids[idx]

    return num_correct, bonus_out, cap_trim
