"""Independent FP32 reference for paged block sparse attention."""

import torch


def generic_block_sparse_attention(
    q, k, v, sparse_block_idx, sparse_block_count, block_shape, **options
):
    """Read each query's logical KV blocks through the page table.

    Lengths and counts are read on the host. The CANN schedule is not used.
    """
    if (
        options["layout_q"] != "TND"
        or options["layout_kv"] != "PA_BBND"
        or options["layout_sparse_pattern"] != 4
        or options["quant_mode"] != 0
        or options["mask_mode"] not in (0, 1)
        or options["residual_block_mode"] not in (0, 1)
        or block_shape[0] != 1
        or options["attn_mask"] is not None
        or options["win_left"] != -1
        or options["win_right"] != -1
    ):
        raise NotImplementedError(
            "torch_native supports unquantized TND/PA_BBND with one query per "
            "block, sparse pattern 4 and mask modes 0 and 1"
        )
    cu_q = options["cu_seqlens_q"]
    lengths = options["seqused_kv"]
    pages = options["block_table"]
    if cu_q is None or lengths is None or pages is None:
        raise ValueError("cu_seqlens_q, seqused_kv and block_table are required")
    if options["seqused_q"] is not None and not torch.equal(
        options["seqused_q"], cu_q.diff().int()
    ):
        raise NotImplementedError("torch_native requires fully used query segments")

    boundaries = cu_q.tolist()
    counts = sparse_block_count.tolist()
    page_size, kv_heads = k.shape[1:3]
    group_size = q.size(1) // kv_heads
    width = block_shape[1]
    offsets = torch.arange(width, device=q.device)
    scale = options["softmax_scale"] or q.size(-1) ** -0.5
    out = torch.zeros_like(q)
    # CANN returns the smallest finite FP32 value for a row with no visible KV.
    lse = torch.full(
        (*q.shape[:2], 1),
        torch.finfo(torch.float32).min,
        dtype=torch.float32,
        device=q.device,
    )
    for batch, length in enumerate(lengths.tolist()):
        start, end = boundaries[batch : batch + 2]
        for row in range(start, end):
            visible = length - (end - row - 1) if options["mask_mode"] else length
            for head in range(kv_heads):
                ids = sparse_block_idx[head, row, : counts[head][row]].long()
                tokens = (ids[:, None] * width + offsets).flatten()
                if options["residual_block_mode"] == 1 and visible % width:
                    # For 11 visible tokens and width 4, add positions 8, 9 and 10.
                    tail = visible - visible % width + offsets[: visible % width]
                    tokens = torch.cat((tokens, tail))
                tokens = tokens[tokens < visible]
                if not tokens.numel():
                    continue

                physical = pages[batch, tokens // page_size].long()
                slot = tokens % page_size
                heads = slice(head * group_size, (head + 1) * group_size)
                keys = k[physical, slot, head].float()
                values = v[physical, slot, head].float()
                scores = (q[row, heads].float() @ keys.T) * scale
                out[row, heads] = (scores.softmax(-1) @ values).to(q.dtype)
                if options["return_softmax_lse"]:
                    lse[row, heads] = scores.logsumexp(-1, keepdim=True)
    return out, lse if options["return_softmax_lse"] else lse.new_empty(0)
