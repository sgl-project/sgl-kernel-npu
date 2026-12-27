"""Pure-PyTorch FP32 reference for GDN fixed-width target verification."""

from typing import Optional

import torch
import torch.nn.functional as F


def _validate_gdn_target_verify_inputs(
    *,
    A_log: Optional[torch.Tensor],
    dt_bias: Optional[torch.Tensor],
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    initial_state_source: torch.Tensor,
    initial_state_indices: torch.Tensor,
    intermediate_states_buffer: torch.Tensor,
    intermediate_state_indices: torch.Tensor,
    cache_steps: int,
    scale: Optional[float],
    use_qk_l2norm: bool,
    l2norm_eps: float,
    gates_are_preactivated: Optional[bool],
    z: Optional[torch.Tensor],
    norm_weight: Optional[torch.Tensor],
    norm_eps: float,
    gate_act: str,
):
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("q, k, and v must have shape [1, tokens, heads, dim]")
    if q.shape[0] != 1 or k.shape[0] != 1 or v.shape[0] != 1:
        raise ValueError("the leading q, k, and v dimension must be one")
    if type(cache_steps) is not int or cache_steps <= 0:
        raise ValueError("cache_steps must be a positive integer")
    tokens = q.shape[1]
    if tokens % cache_steps != 0:
        raise ValueError("tokens must be divisible by positive cache_steps")
    if k.shape[1] != tokens or v.shape[1] != tokens:
        raise ValueError("q, k, and v token dimensions must match")

    batch = tokens // cache_steps
    h_q, key_dim = q.shape[2:]
    h_k = k.shape[2]
    h_v, value_dim = v.shape[2:]
    if h_q <= 0 or h_k <= 0 or h_v <= 0 or key_dim <= 0 or value_dim <= 0:
        raise ValueError("head counts and head dimensions must be positive")
    if k.shape[3] != key_dim:
        raise ValueError("q and k key dimensions must match")
    if h_v % h_q != 0 or h_v % h_k != 0:
        raise ValueError("value heads must be divisible by q and k heads")
    if key_dim > 256:
        raise ValueError("key dimensions greater than 256 are unsupported")
    if gate_act not in ("silu", "sigmoid"):
        raise ValueError("gate_act must be 'silu' or 'sigmoid'")

    if a.ndim not in (2, 3) or b.ndim not in (2, 3):
        raise ValueError("a and b must have shape [tokens, H_v] or [1, tokens, H_v]")
    a_has_leading_singleton = a.ndim == 3
    b_has_leading_singleton = b.ndim == 3
    if a_has_leading_singleton != b_has_leading_singleton:
        raise ValueError("a and b must use the leading singleton together")
    if gates_are_preactivated is None:
        gates_are_preactivated = a_has_leading_singleton
    if a.ndim == 3:
        if a.shape[0] != 1:
            raise ValueError("3D a must have a leading singleton dimension")
        a = a.squeeze(0)
    if b.ndim == 3:
        if b.shape[0] != 1:
            raise ValueError("3D b must have a leading singleton dimension")
        b = b.squeeze(0)
    if tuple(a.shape) != (tokens, h_v):
        raise ValueError("a must have shape [tokens, H_v]")
    if tuple(b.shape) != (tokens, h_v):
        raise ValueError("b must have shape [tokens, H_v]")

    if not gates_are_preactivated:
        if A_log is None or dt_bias is None:
            raise ValueError(
                "A_log and dt_bias are required when gates_are_preactivated is False"
            )
        if A_log.numel() != h_v or dt_bias.numel() != h_v:
            raise ValueError("A_log and dt_bias must each contain H_v elements")

    if initial_state_source.ndim != 4 or tuple(initial_state_source.shape[1:]) != (
        h_v,
        value_dim,
        key_dim,
    ):
        raise ValueError("initial state must have shape [pool, H_v, V, K]")
    if intermediate_states_buffer.ndim != 5 or tuple(
        intermediate_states_buffer.shape[1:]
    ) != (cache_steps, h_v, value_dim, key_dim):
        raise ValueError("intermediate state must have shape [scratch, T, H_v, V, K]")
    if initial_state_source.dtype != intermediate_states_buffer.dtype:
        raise ValueError("persistent and intermediate state dtypes must match")
    if initial_state_source.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise ValueError("state dtype must be float32, bfloat16, or float16")

    if initial_state_indices.ndim != 1 or initial_state_indices.numel() < batch:
        raise ValueError("initial_state_indices must contain at least B entries")
    if (
        intermediate_state_indices.ndim != 1
        or intermediate_state_indices.numel() < batch
    ):
        raise ValueError("intermediate_state_indices must contain at least B entries")
    if initial_state_indices.dtype not in (torch.int32, torch.int64):
        raise ValueError("initial_state_indices must be int32 or int64")
    if intermediate_state_indices.dtype not in (torch.int32, torch.int64):
        raise ValueError("intermediate_state_indices must be int32 or int64")

    if (z is None) != (norm_weight is None):
        raise ValueError("z and norm_weight must be provided together")
    if z is not None:
        assert norm_weight is not None
        if z.ndim != 4 or tuple(z.shape) != (1, tokens, h_v, value_dim):
            raise ValueError("z must have shape [1, tokens, H_v, V]")
        if norm_weight.ndim != 1 or norm_weight.shape[0] != value_dim:
            raise ValueError("norm_weight must have shape [V]")
        if norm_eps <= 0:
            raise ValueError("norm_eps must be positive")

    tensors = [
        q,
        k,
        v,
        a,
        b,
        initial_state_source,
        initial_state_indices,
        intermediate_states_buffer,
        intermediate_state_indices,
    ]
    if A_log is not None:
        tensors.append(A_log)
    if dt_bias is not None:
        tensors.append(dt_bias)
    if z is not None:
        tensors.append(z)
    if norm_weight is not None:
        tensors.append(norm_weight)
    if any(t.device != q.device for t in tensors):
        raise ValueError("all tensors must be on the same device")

    if scale is None:
        scale = key_dim**-0.5
    if scale <= 0:
        raise ValueError("scale must be positive")
    if l2norm_eps <= 0:
        raise ValueError("l2norm_eps must be positive")

    return (
        a,
        b,
        batch,
        tokens,
        h_q,
        h_k,
        h_v,
        key_dim,
        value_dim,
        float(scale),
        bool(gates_are_preactivated),
    )


def gdn_target_verify(
    *,
    A_log: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    initial_state_source: torch.Tensor,
    initial_state_indices: torch.Tensor,
    intermediate_states_buffer: torch.Tensor,
    intermediate_state_indices: torch.Tensor,
    cache_steps: int,
    scale: Optional[float] = None,
    use_qk_l2norm: bool = True,
    l2norm_eps: float = 1e-6,
    gates_are_preactivated: Optional[bool] = None,
    z: Optional[torch.Tensor] = None,
    norm_weight: Optional[torch.Tensor] = None,
    norm_eps: float = 1e-6,
    gate_act: str = "silu",
) -> torch.Tensor:
    """Reference FP32 GDN target verification with per-step snapshots and optional gated RMSNorm."""
    (
        a,
        b,
        batch,
        tokens,
        h_q,
        h_k,
        h_v,
        key_dim,
        value_dim,
        scale_f,
        preactivated,
    ) = _validate_gdn_target_verify_inputs(
        A_log=A_log,
        dt_bias=dt_bias,
        q=q,
        k=k,
        v=v,
        a=a,
        b=b,
        initial_state_source=initial_state_source,
        initial_state_indices=initial_state_indices,
        intermediate_states_buffer=intermediate_states_buffer,
        intermediate_state_indices=intermediate_state_indices,
        cache_steps=cache_steps,
        scale=scale,
        use_qk_l2norm=use_qk_l2norm,
        l2norm_eps=l2norm_eps,
        gates_are_preactivated=gates_are_preactivated,
        z=z,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        gate_act=gate_act,
    )

    out = torch.empty((1, tokens, h_v, value_dim), dtype=v.dtype, device=v.device)
    if tokens == 0:
        return out

    qf = q[0].float()
    kf = k[0].float()
    vf = v[0].float()
    if use_qk_l2norm:
        qf = qf * torch.rsqrt(qf.square().sum(dim=-1, keepdim=True) + l2norm_eps)
        kf = kf * torch.rsqrt(kf.square().sum(dim=-1, keepdim=True) + l2norm_eps)
    qf = qf.repeat_interleave(h_v // h_q, dim=1) * scale_f
    kf = kf.repeat_interleave(h_v // h_k, dim=1)

    if preactivated:
        decay = a.float().exp()
        beta = b.float()
    else:
        assert A_log is not None and dt_bias is not None
        neg_exp_a = -A_log.float().reshape(1, h_v).exp()
        dt_b = dt_bias.float().reshape(1, h_v)
        log_decay = neg_exp_a * F.softplus(a.float() + dt_b, beta=1.0, threshold=20.0)
        decay = log_decay.exp()
        beta = b.float().sigmoid()

    zf = z[0].float() if z is not None else None
    nw = norm_weight.float().reshape(1, value_dim) if norm_weight is not None else None

    for request in range(batch):
        source = int(initial_state_indices[request].item())
        destination = int(intermediate_state_indices[request].item())
        state = (
            initial_state_source[source].float().clone()
            if source >= 0
            else torch.zeros(
                (h_v, value_dim, key_dim), dtype=torch.float32, device=q.device
            )
        )
        for step in range(cache_steps):
            token = request * cache_steps + step
            state = state * decay[token].reshape(h_v, 1, 1)
            predicted = torch.einsum("hvk,hk->hv", state, kf[token])
            delta = (vf[token] - predicted) * beta[token].unsqueeze(-1)
            state = state + delta.unsqueeze(-1) * kf[token].unsqueeze(-2)
            o_raw = torch.einsum("hvk,hk->hv", state, qf[token])
            if zf is not None and nw is not None:
                rstd = torch.rsqrt(o_raw.square().mean(dim=-1, keepdim=True) + norm_eps)
                act = (
                    F.silu(zf[token])
                    if gate_act == "silu"
                    else torch.sigmoid(zf[token])
                )
                o_val = (o_raw * rstd) * nw * act
            else:
                o_val = o_raw
            out[0, token].copy_(o_val.to(out.dtype))
            if destination >= 0:
                intermediate_states_buffer[destination, step].copy_(
                    state.to(intermediate_states_buffer.dtype)
                )
    return out
