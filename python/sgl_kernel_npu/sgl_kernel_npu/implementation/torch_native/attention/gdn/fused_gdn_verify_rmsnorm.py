"""Pure PyTorch FP32 reference for 3-in-1 GDN Speculative Verify (+ optional Gated RMSNorm)."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F


def _recurrent_gdn_verify_ref(
    q_raw: torch.Tensor,  # [B, K, NK, D]
    k_raw: torch.Tensor,  # [B, K, NK, D]
    v_raw: torch.Tensor,  # [B, K, NV, D]
    a: torch.Tensor,  # [B, K, NV]
    b: torch.Tensor,  # [B, K, NV]
    A_log: torch.Tensor,  # [NV]
    dt_bias: torch.Tensor,  # [NV]
    ssm_states: torch.Tensor,  # [NUM_SLOTS, NV, D, D]
    cache_indices: torch.Tensor,  # [B]
    eps: float = 1e-6,
    out_dtype: torch.dtype = torch.bfloat16,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, K, NK, D = q_raw.shape
    NV = v_raw.shape[2]
    gqa = NV // NK
    scale = D**-0.5

    qf = q_raw.float()
    kf = k_raw.float()
    vf = v_raw.float()
    q_norm = qf * torch.rsqrt(qf.pow(2).sum(dim=-1, keepdim=True) + eps)
    k_norm = kf * torch.rsqrt(kf.pow(2).sum(dim=-1, keepdim=True) + eps)

    q_n = q_norm.to(torch.bfloat16).float()
    k_n = k_norm.to(torch.bfloat16).float()

    g_step = -torch.exp(A_log.float()).view(1, 1, NV) * F.softplus(
        a.float() + dt_bias.float().view(1, 1, NV)
    )
    beta = torch.sigmoid(b.float())
    rec_g = torch.cumsum(g_step, dim=1)

    state = torch.zeros((B, NV, D, D), dtype=torch.float32, device=q_raw.device)
    slots = cache_indices[:B].to(torch.int64)
    valid = slots >= 0
    if valid.any():
        state[valid] = ssm_states[slots[valid]].float()

    out = torch.empty((B, K, NV, D), dtype=torch.float32, device=q_raw.device)
    rec_v = torch.empty((B, K, NV, D), dtype=torch.float32, device=q_raw.device)

    for t in range(K):
        qt = q_n[:, t].repeat_interleave(gqa, dim=1)
        kt = k_n[:, t].repeat_interleave(gqa, dim=1)
        vt = vf[:, t]
        gt = torch.exp(g_step[:, t])[:, :, None, None]
        bt = beta[:, t][:, :, None]

        state = state * gt
        v_pred = torch.einsum("bhvk,bhk->bhv", state, kt)
        delta_t = bt * (vt - v_pred)
        rec_v[:, t] = delta_t
        state = state + torch.einsum("bhv,bhk->bhvk", delta_t, kt)
        out[:, t] = torch.einsum("bhvk,bhk->bhv", state, qt) * scale

    return (
        out.to(out_dtype),
        k_n.to(torch.bfloat16),
        rec_v.to(torch.bfloat16),
        rec_g.to(torch.float32),
    )


def _conv1d_gdn_verify_ref(
    qkvz: torch.Tensor,
    ba: torch.Tensor,
    conv_weights_t: torch.Tensor,
    conv_states: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    batch_size: int,
    k_ver: int,
    num_k_heads: int,
    num_v_heads: int,
    head_dim: int = 128,
    eps: float = 1e-6,
    query_start_loc: Optional[torch.Tensor] = None,
    workspace=None,
    linear_layer_idx: int = 0,
    conv_bias: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    qkv_dim = (2 * num_k_heads + num_v_heads) * head_dim
    win_len = conv_states.shape[1]
    x_in = qkvz[: batch_size * k_ver, :qkv_dim].view(batch_size, k_ver, qkv_dim)
    w = conv_weights_t.float()
    b_conv = conv_bias.float() if conv_bias is not None else None

    mixed_qkv = torch.empty(
        (batch_size, k_ver, qkv_dim), dtype=torch.bfloat16, device=qkvz.device
    )
    has_qsl = (
        query_start_loc is not None
        and query_start_loc.ndim == 1
        and query_start_loc.shape[0] >= batch_size + 1
    )
    slots_list = cache_indices[:batch_size].to(torch.int64).tolist()
    qsl_list = query_start_loc.to(torch.int64).tolist() if has_qsl else None

    for i_b in range(batch_size):
        slot = slots_list[i_b]
        valid = slot >= 0 and (not has_qsl or qsl_list[i_b + 1] > qsl_list[i_b])
        if valid:
            old_tail = conv_states[slot, win_len - 3 : win_len].clone()
            conv_states[slot, 0].copy_(old_tail[1])
            conv_states[slot, 1].copy_(old_tail[2])
            s0, s1, s2 = old_tail[0].float(), old_tail[1].float(), old_tail[2].float()
        else:
            zeros = torch.zeros((qkv_dim,), dtype=torch.float32, device=qkvz.device)
            s0, s1, s2 = zeros, zeros, zeros
        for t in range(k_ver):
            xt = x_in[i_b, t]
            if valid:
                conv_states[slot, 2 + t].copy_(xt)
            xf = xt.float()
            acc = s0 * w[0] + s1 * w[1] + s2 * w[2] + xf * w[3]
            if b_conv is not None:
                acc = acc + b_conv
            mixed_qkv[i_b, t] = F.silu(acc).to(torch.bfloat16)
            s0, s1, s2 = s1, s2, xf

    ba_3d = ba[: batch_size * k_ver].view(batch_size, k_ver, 2 * num_v_heads)
    b_in = ba_3d[:, :, :num_v_heads].contiguous()
    a_in = ba_3d[:, :, num_v_heads:].contiguous()

    q_dim = num_k_heads * head_dim
    k_dim = num_k_heads * head_dim
    v_dim = num_v_heads * head_dim
    q_raw, k_raw, v_raw = torch.split(mixed_qkv, [q_dim, k_dim, v_dim], dim=-1)
    out, rec_k, rec_v, rec_g = _recurrent_gdn_verify_ref(
        q_raw.view(batch_size, k_ver, num_k_heads, head_dim),
        k_raw.view(batch_size, k_ver, num_k_heads, head_dim),
        v_raw.view(batch_size, k_ver, num_v_heads, head_dim),
        a_in,
        b_in,
        A_log,
        dt_bias,
        ssm_states,
        cache_indices,
        eps=eps,
        out_dtype=qkvz.dtype,
    )
    if workspace is not None and getattr(workspace, "rec_k_all", None) is not None:
        workspace.rec_k_all[linear_layer_idx, :batch_size].copy_(rec_k)
        workspace.rec_v_all[linear_layer_idx, :batch_size].copy_(rec_v)
        workspace.rec_g_all[linear_layer_idx, :batch_size].copy_(rec_g)
    return out, rec_k, rec_v, rec_g


def fused_gdn_verify_rmsnorm(
    qkvz: torch.Tensor,
    ba: torch.Tensor,
    conv_weights_t: torch.Tensor,
    conv_states: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    norm_weight: Optional[torch.Tensor],
    *,
    batch_size: int,
    k_ver: int,
    num_k_heads: int,
    num_v_heads: int,
    head_dim: int = 128,
    scale: Optional[float] = None,
    eps: float = 1e-6,
    norm_eps: float = 1e-6,
    activation: str = "silu",
    query_start_loc: Optional[torch.Tensor] = None,
    workspace=None,
    linear_layer_idx: int = 0,
    conv_bias: Optional[torch.Tensor] = None,
):
    """Exact FP32 reference: Conv1d + GDN Verify (+ optional RMSNorm(o) * gate(z))."""
    apply_norm = norm_weight is not None
    act = str(activation).lower()
    if apply_norm and act not in ("silu", "swish", "sigmoid"):
        raise ValueError(f"Unsupported activation: {activation!r}")

    dev = qkvz.device
    if batch_size == 0:
        return (
            torch.empty((0, num_v_heads * head_dim), dtype=qkvz.dtype, device=dev),
            torch.empty(
                (0, k_ver, num_k_heads, head_dim), dtype=torch.bfloat16, device=dev
            ),
            torch.empty(
                (0, k_ver, num_v_heads, head_dim), dtype=torch.bfloat16, device=dev
            ),
            torch.empty((0, k_ver, num_v_heads), dtype=torch.float32, device=dev),
        )

    core_out, rec_k, rec_v, rec_g = _conv1d_gdn_verify_ref(
        qkvz,
        ba,
        conv_weights_t,
        conv_states,
        A_log,
        dt_bias,
        ssm_states,
        cache_indices,
        batch_size=batch_size,
        k_ver=k_ver,
        num_k_heads=num_k_heads,
        num_v_heads=num_v_heads,
        head_dim=head_dim,
        eps=eps,
        query_start_loc=query_start_loc,
        workspace=workspace,
        linear_layer_idx=linear_layer_idx,
        conv_bias=conv_bias,
    )

    qkv_dim = (2 * num_k_heads + num_v_heads) * head_dim
    x = core_out.view(batch_size * k_ver, num_v_heads, head_dim).float()
    if scale is not None:
        default_scale = float(head_dim**-0.5)
        if float(scale) != default_scale:
            x = x * (float(scale) / default_scale)
    if apply_norm:
        z = (
            qkvz[: batch_size * k_ver, qkv_dim : qkv_dim + num_v_heads * head_dim]
            .view(batch_size * k_ver, num_v_heads, head_dim)
            .float()
        )
        rstd = torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + float(norm_eps))
        gate = torch.sigmoid(z) if act == "sigmoid" else F.silu(z)
        y = (x * rstd) * norm_weight.float()[None, None, :] * gate
    else:
        y = x

    has_qsl = (
        query_start_loc is not None
        and query_start_loc.ndim == 1
        and query_start_loc.shape[0] >= batch_size + 1
    )
    valid = cache_indices[:batch_size] >= 0
    if has_qsl:
        valid = valid & (
            query_start_loc[1 : batch_size + 1] > query_start_loc[:batch_size]
        )
    y = y.view(batch_size, k_ver, num_v_heads, head_dim)
    y = torch.where(valid[:, None, None, None], y, torch.zeros_like(y))
    out = y.reshape(batch_size * k_ver, num_v_heads * head_dim).to(qkvz.dtype)
    return out, rec_k, rec_v, rec_g
