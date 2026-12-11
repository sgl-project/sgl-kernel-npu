"""Torch reference of the W8A8 fused MoE computed by ``mega_moe_a3``.

The reference follows the kernel's arithmetic step by step with int32 integer
accumulation, so it checks routing, row layout and quantization rather than
only the final value:

* x rows: per-token dynamic int8, ``q = rint(x * 127 / max|x|)``
* GMM1: int32 accumulation, then row scale and per-channel weight scale
* activation, then per-row dynamic int8 again
* GMM2: int32 accumulation, row scale and per-channel weight scale
* combine: fp32 weighted sum of the expert outputs of a token

Each rank quantizes its own tokens, all ranks exchange the quantized pairs with
collectives, and every rank evaluates its local experts in the kernel's row
order: expert-major, then source rank, then (token, k) scan order on the source.
"""

from __future__ import annotations

from typing import Optional

import torch


def quantize_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row dynamic int8, as the kernel does it.

    Returns the int8 rows and the fp32 dequant scale broadcastable against a row,
    i.e. shaped ``[rows, 1]``. A row whose maximum is zero keeps ``inv = 127``, so
    its quantized values are all zero and its scale is ``1/127``.
    """

    xf = x.float()
    max_abs = xf.abs().amax(dim=-1, keepdim=True)
    inv = torch.where(
        max_abs > 0, 127.0 / max_abs.clamp_min(1e-30), torch.full_like(max_abs, 127.0)
    )
    q = torch.round(xf * inv).to(torch.int32).clamp_(-127, 127).to(torch.int8)
    return q, 1.0 / inv


def apply_activation(
    gate: torch.Tensor,
    up: torch.Tensor,
    activation: str,
    clamp: float,
    params: Optional[dict],
) -> torch.Tensor:
    """Same formulas as the kernel (and the stock kernel's gated_activation.hpp)."""

    params = params or {}
    if activation == "swiglu":
        if clamp > 0:
            gate = gate.clamp(max=clamp)
            up = up.clamp(-clamp, clamp)
        return (gate * torch.sigmoid(gate)) * up
    if activation == "swiglustep":
        if clamp > 0:
            up = up.clamp(-clamp, clamp)
        act = gate * torch.sigmoid(gate)
        if clamp > 0:
            act = act.clamp(max=clamp)
        return act * up
    if activation == "swigluoai":
        if clamp > 0:
            gate = gate.clamp(max=clamp)
            up = up.clamp(-clamp, clamp)
        alpha = float(params.get("alpha", 1.702))
        beta = float(params.get("beta", 1.0))
        return (gate * torch.sigmoid(alpha * gate)) * (up + beta)
    if activation == "situglu":
        beta = float(params.get("beta", 1.0))
        linear_beta = float(params.get("linear_beta", 0.0))
        gate_t = beta * torch.tanh(gate / beta) * torch.sigmoid(gate)
        up_t = linear_beta * torch.tanh(up / linear_beta) if linear_beta > 0 else up
        return gate_t * up_t
    raise ValueError(f"unknown activation {activation!r}")


def moe_layer(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    active_mask: Optional[torch.Tensor],
    w13: list[torch.Tensor],
    w2: list[torch.Tensor],
    s13: list[torch.Tensor],
    s2: list[torch.Tensor],
    ep_size: int,
    rank: int,
    activation: str = "swiglu",
    clamp: float = 0.0,
    params: Optional[dict] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns (bf16 output rows [tokens, hidden], int32 token counts of the local experts)."""

    device = x.device
    tokens, hidden = x.shape
    local_experts = len(w13)
    num_experts = local_experts * ep_size
    ids = topk_ids.to(torch.int64)
    weights = topk_weights.to(torch.float32)
    active = (
        torch.ones(tokens, dtype=torch.bool, device=device)
        if active_mask is None
        else active_mask.to(torch.bool)
    )
    # The provider counts and dispatches every mask-active pair with a valid id; a zero
    # routing weight still occupies a slot and is counted.
    pair_counted = active[:, None] & (ids >= 0) & (ids < num_experts)
    pair_active = pair_counted & (weights != 0)

    # Local pairs in (token asc, k asc) order.
    pair_tok, pair_k = pair_active.nonzero(as_tuple=True)
    pair_expert = ids[pair_tok, pair_k]
    pair_weight = weights[pair_tok, pair_k]
    qx, sx = quantize_rows(x)
    pair_rows = qx[pair_tok]
    pair_scale = sx[pair_tok, 0]

    counted_expert = ids[pair_counted]
    counts = torch.zeros(num_experts, dtype=torch.int32, device=device)
    counts.scatter_add_(
        0, counted_expert, torch.ones_like(counted_expert, dtype=torch.int32)
    )
    gathered_counts = torch.zeros(
        ep_size * num_experts, dtype=torch.int32, device=device
    )
    torch.distributed.all_gather_into_tensor(gathered_counts, counts)
    counts_all = gathered_counts.view(ep_size, num_experts)

    # Pad the pair lists to a common length and exchange them. Integers and floats
    # travel separately: one torch.cat over both would promote the token indices to
    # float32, and index_add_ rejects a floating index.
    max_pairs = torch.tensor([pair_tok.numel()], dtype=torch.int64, device=device)
    torch.distributed.all_reduce(max_pairs, op=torch.distributed.ReduceOp.MAX)
    max_pairs = int(max_pairs.item())
    pad = max_pairs - pair_tok.numel()

    def padded(values, dtype):
        return torch.nn.functional.pad(values.reshape(1, -1), (0, pad)).to(dtype)

    meta_int = torch.cat(
        [padded(pair_expert, torch.int64), padded(pair_tok, torch.int64)], dim=0
    )
    meta_float = torch.cat(
        [padded(pair_weight, torch.float32), padded(pair_scale, torch.float32)], dim=0
    )
    rows = torch.zeros(max_pairs, hidden, dtype=torch.int8, device=device)
    rows[: pair_tok.numel()] = pair_rows
    int_gather = [torch.zeros_like(meta_int) for _ in range(ep_size)]
    float_gather = [torch.zeros_like(meta_float) for _ in range(ep_size)]
    rows_gather = [torch.zeros_like(rows) for _ in range(ep_size)]
    torch.distributed.all_gather(int_gather, meta_int)
    torch.distributed.all_gather(float_gather, meta_float)
    torch.distributed.all_gather(rows_gather, rows)

    y = torch.zeros(tokens, hidden, dtype=torch.float32, device=device)
    token_nums = torch.zeros(local_experts, dtype=torch.int32, device=device)
    inter = w13[0].shape[1] // 2
    for local in range(local_experts):
        expert = rank * local_experts + local
        token_nums[local] = counts_all[:, expert].sum()
        src_rows, src_scale, src_w, src_tok, src_rank = [], [], [], [], []
        for src in range(ep_size):
            meta, floats, all_rows = (
                int_gather[src],
                float_gather[src],
                rows_gather[src],
            )
            sel = (meta[0] == expert).nonzero(as_tuple=True)[0]
            if sel.numel() == 0:
                continue
            src_rows.append(all_rows[sel])
            src_scale.append(floats[1][sel])
            src_w.append(floats[0][sel])
            src_tok.append(meta[1][sel])
            src_rank.append(torch.full_like(sel, src))
        if not src_rows:
            continue
        a = torch.cat(src_rows).to(torch.int32)
        row_scale = torch.cat(src_scale).unsqueeze(-1)
        gate_up = (
            (a @ w13[local].to(torch.int32)).float() * row_scale * s13[local].float()
        )
        act = apply_activation(
            gate_up[:, :inter], gate_up[:, inter:], activation, clamp, params
        )
        # The kernel stores the activation as bf16 before it quantizes the row.
        qa, sa = quantize_rows(act.to(torch.bfloat16).float())
        out = (
            (qa.to(torch.int32) @ w2[local].to(torch.int32)).float()
            * sa
            * s2[local].float()
        )
        mine = torch.cat(src_rank) == rank
        if mine.any():
            tokens_mine = torch.cat(src_tok)[mine]
            contrib = out[mine].float() * torch.cat(src_w)[mine].unsqueeze(-1)
            y.index_add_(0, tokens_mine, contrib)
    return y.to(torch.bfloat16), token_nums
