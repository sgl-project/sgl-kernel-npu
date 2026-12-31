"""Ascend NPU fallbacks for the Unlimited-OCR-2 DASH attention operators."""

from __future__ import annotations

import torch


@torch.no_grad()
def dash_sparse_attn_prefill(
    q,
    k_cache,
    v_cache,
    topk_idx,
    blk_bias,
    block_table,
    cu_seqlens_q,
    seq_lens,
    prefix_lens,
    max_query_len: int,
    num_kv_heads: int,
    sm_scale: float,
    output,
    local_blocks: int,
    sparse_block_size: int,
    tile: int = 1024,
    *,
    cu_seqlens_q_host: list[int] | None = None,
    prefix_lens_host: list[int] | None = None,
) -> None:
    """Block-driven DASH prefill for Ascend.

    Queries are processed in tiles. Each tile gathers the dense logical block
    prefix through its last causal block, so one gather and one matmul cover
    hundreds of queries that previously ran one program each. Extra blocks are
    hidden by the original top-k/local/causal mask; the dense form avoids a
    sorted ``unique`` union and ``searchsorted`` on every tile.

    Everything stays in the ``[H, C, U*bs]`` layout the key matmul produces: the
    value matmul is then a batch-of-H bmm instead of a batch-of-C*H one, and the
    selection mask is built as a ``[1, C, U, bs]`` broadcast from a ``[C, U]``
    scatter. Both matter on Ascend, where an expanded-then-reshaped operand is
    materialised (16 GB at C=2606) and a 3-D scatter takes milliseconds.
    """
    Nq, Hq, D = q.shape
    H = num_kv_heads
    # The checkpoint is MHA; the layout below has no separate query-head axis.
    assert Hq == H, f"NPU DASH prefill needs MHA, got {Hq} q heads / {H} kv heads"
    bs = sparse_block_size
    dev = q.device
    has_bias = blk_bias is not None
    dt = q.dtype
    off_bs = torch.arange(bs, device=dev)
    # Both are batch host lists when the backend can supply them; tolist() here
    # would sync the device once per layer.
    cu_cpu = (
        cu_seqlens_q_host if cu_seqlens_q_host is not None else cu_seqlens_q.tolist()
    )
    prefix_cpu = (
        prefix_lens_host if prefix_lens_host is not None else prefix_lens.tolist()
    )
    idx_all = topk_idx[0]
    bias_all = blk_bias[0] if has_bias else None

    for r in range(len(cu_cpu) - 1):
        a0, b0 = int(cu_cpu[r]), int(cu_cpu[r + 1])
        if b0 <= a0:
            continue
        bt = block_table[r]
        base = prefix_cpu[r]
        for c0 in range(a0, b0, tile):
            c1 = min(c0 + tile, b0)
            C = c1 - c0
            qp = base + torch.arange(c0 - a0, c1 - a0, device=dev, dtype=torch.long)
            ls = (qp - local_blocks * bs + 1).clamp(min=0)
            kv_len = qp + 1
            qb = qp // bs

            # The causal blocks form a dense logical prefix. The old exact union
            # sorted top-k and local block ids on every tile, although its working
            # set is already close to this prefix on the target page shapes. Keep
            # the same visibility mask, but address the dense columns directly.
            U = min(int(bt.shape[0]), (base + c1 - 1 - a0) // bs + 1)
            logical = torch.arange(U, device=dev)
            ids = idx_all[c0:c1]
            valid = (ids >= 0) & (ids < U)
            safe = ids.clamp(min=0, max=U - 1)

            # Padding slots (-1) resolve to block 0; write valid remote slots
            # only so they cannot select block 0 accidentally.
            keep = valid.flatten()
            flat_sel = torch.arange(C * ids.shape[1], device=dev)
            dst = (flat_sel // ids.shape[1] * U + safe.flatten())[keep]
            sel = torch.zeros(C * U, dtype=torch.bool, device=dev)
            sel.scatter_(0, dst, True)
            sel = sel.view(C, U)

            pages = bt[:U]
            k_u = (
                k_cache.index_select(0, pages).permute(2, 0, 1, 3).reshape(H, U * bs, D)
            )
            v_u = (
                v_cache.index_select(0, pages).permute(2, 0, 1, 3).reshape(H, U * bs, D)
            )

            qh = q[c0:c1].permute(1, 0, 2).contiguous()
            lg = torch.bmm(qh, k_u.transpose(1, 2)).float().mul_(sm_scale)  # [H, C, N]

            pos_u = (logical[:, None] * bs + off_bs[None, :]).view(1, 1, U, bs)
            ls4 = ls.view(1, C, 1, 1)
            kvl4 = kv_len.view(1, C, 1, 1)
            qp4 = qp.view(1, C, 1, 1)
            tail = pos_u < kvl4
            before_local = pos_u < ls4
            if has_bias:
                bias_flat = torch.zeros(C * U, dtype=torch.float32, device=dev)
                bias_flat.scatter_(0, dst, bias_all[c0:c1].float().flatten()[keep])
                # Train parity: the local window contributes without bias, so a
                # selected block carries its bias only strictly below ls.
                lg = lg.view(H, C, U, bs) + bias_flat.view(1, C, U, 1) * (
                    sel.view(1, C, U, 1) & before_local
                )
            else:
                lg = lg.view(H, C, U, bs)

            allow = (
                sel.view(1, C, U, 1) & before_local | (pos_u >= ls4) & (pos_u <= qp4)
            ) & tail
            empty = ~allow.any(dim=-1).any(dim=-1)  # [1, C]
            lg = lg.masked_fill(~allow, float("-inf"))
            lg = lg.masked_fill(empty[:, :, None, None], 0.0)

            probs = torch.softmax(lg.view(H, C, U * bs), dim=-1).to(dt)
            out = torch.bmm(probs, v_u)  # [H, C, D]
            out = out.masked_fill(empty[:, :, None], 0.0)
            output[c0:c1].copy_(out.permute(1, 0, 2).to(output.dtype))


def dash_sparse_attn_decode(
    q,
    k_cache,
    v_cache,
    topk_idx,
    blk_bias,
    block_table,
    seq_lens,
    num_kv_heads: int,
    sm_scale: float,
    output,
    decode_query_len: int,
    local_blocks: int,
    sparse_block_size: int,
    real_topk: int | None = None,
) -> None:
    """Torch fallback for DASH decode on Ascend.

    Handles GQA and per-head router indices. Gathers the selected pages first
    and upcasts only those slices: converting the whole paged pool per layer
    would dominate the step. Only the first ``real_topk`` router slots are read
    when ``real_topk`` is given.
    """
    if decode_query_len != 1:
        raise NotImplementedError(
            "DASH decode fallback supports one query per request; got "
            f"decode_query_len={decode_query_len}"
        )
    if real_topk is not None:
        n_active = max(0, min(topk_idx.shape[-1], int(real_topk)))
        topk_idx = topk_idx[..., :n_active]
        if blk_bias is not None:
            blk_bias = blk_bias[..., :n_active]
    total_q, num_heads, head_dim = q.shape
    gqa = num_heads // num_kv_heads
    bs = sparse_block_size
    has_bias = blk_bias is not None
    off_bs = torch.arange(bs, device=q.device)
    seq_lens_cpu = seq_lens.detach().to("cpu").tolist()
    max_blocks = block_table.shape[1]
    v_head_dim = v_cache.shape[-1]

    for r, seq_len in enumerate(seq_lens_cpu):
        q_pos = seq_len - 1
        if q_pos < 0:
            for kh in range(num_kv_heads):
                h0 = kh * gqa
                output[r, h0 : h0 + gqa].zero_()
            continue
        kv_len = q_pos + 1
        local_start = max(0, q_pos - local_blocks * bs + 1)
        q_blk = q_pos // bs

        lbs = torch.arange(q_blk - local_blocks, q_blk + 1, device=q.device)
        lbs = lbs[(lbs >= 0) & (lbs < max_blocks)]
        if lbs.numel():
            local_pages = block_table[r].index_select(0, lbs)
            local_pos = lbs[:, None] * bs + off_bs[None, :]
            local_keep = (
                (local_pos >= local_start) & (local_pos <= q_pos) & (local_pos < kv_len)
            )
        else:
            local_pages = lbs
            local_keep = None

        for kh in range(num_kv_heads):
            h0 = kh * gqa
            q_h = q[r, h0 : h0 + gqa].to(torch.float32)
            logits = []
            vals = []

            idx = topk_idx[kh, r]
            valid = (idx >= 0) & (idx < max_blocks)
            idx_v = idx[valid]
            if idx_v.numel():
                pages = block_table[r].index_select(0, idx_v)
                k_all = k_cache.index_select(0, pages)[:, :, kh, :].to(torch.float32)
                v_all = v_cache.index_select(0, pages)[:, :, kh, :].to(torch.float32)
                pos = idx_v[:, None] * bs + off_bs[None, :]
                keep = (pos >= 0) & (pos < local_start) & (pos < kv_len)
                lg = torch.einsum("hd,nkd->hnk", q_h, k_all) * sm_scale
                if has_bias:
                    lg = lg + blk_bias[kh, r][valid].to(torch.float32)[None, :, None]
                lg = lg.masked_fill(~keep[None], float("-inf"))
                logits.append(lg.reshape(gqa, -1))
                vals.append(v_all.reshape(-1, v_head_dim))

            if local_pages.numel():
                k_loc = k_cache.index_select(0, local_pages)[:, :, kh, :].to(
                    torch.float32
                )
                v_loc = v_cache.index_select(0, local_pages)[:, :, kh, :].to(
                    torch.float32
                )
                lg = torch.einsum("hd,nkd->hnk", q_h, k_loc) * sm_scale
                lg = lg.masked_fill(~local_keep[None], float("-inf"))
                logits.append(lg.reshape(gqa, -1))
                vals.append(v_loc.reshape(-1, v_head_dim))

            if logits:
                lg = torch.cat(logits, dim=-1)
                vv = torch.cat(vals, dim=0)
                empty = torch.isneginf(lg).all(dim=-1)
                if empty.any():
                    lg = lg.masked_fill(empty[:, None], 0.0)
                out_h = torch.softmax(lg, dim=-1) @ vv
                out_h[empty] = 0.0
            else:
                out_h = torch.zeros(
                    (gqa, v_head_dim), dtype=torch.float32, device=q.device
                )
            output[r, h0 : h0 + gqa] = out_h.to(output.dtype)
