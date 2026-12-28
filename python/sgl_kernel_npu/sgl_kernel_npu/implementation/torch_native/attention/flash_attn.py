"""Independent CPU FP32 reference for paged FP16/BF16 grouped-query attention."""

import torch


def _attention(query, key, value, scale, causal):
    """Group query heads by KV head so keys and values can be broadcast."""
    q_len, heads, dim = query.shape
    kv_len, kv_heads, _ = key.shape
    query = query.transpose(0, 1).reshape(kv_heads, heads // kv_heads, q_len, dim)
    key = key.transpose(0, 1).unsqueeze(1)
    value = value.transpose(0, 1).unsqueeze(1)
    scores = (query @ key.transpose(-1, -2)) * scale
    if causal:
        # Packed queries correspond to the last q_len positions of the KV sequence.
        q_pos = torch.arange(q_len, device=query.device) + kv_len - q_len
        kv_pos = torch.arange(kv_len, device=query.device)
        scores.masked_fill_(kv_pos[None, :] > q_pos[:, None], -torch.inf)
    lse = torch.logsumexp(scores, dim=-1)
    output = scores.softmax(dim=-1) @ value
    return output.flatten(0, 1).transpose(0, 1), lse.flatten(0, 1)


def flash_attn(
    q,
    k,
    v,
    *,
    block_table=None,
    cu_seqlens_q=None,
    cu_seqlens_kv=None,
    seqused_q=None,
    seqused_kv=None,
    sinks=None,
    attn_mask=None,
    metadata=None,
    softmax_scale=1.0,
    mask_mode=0,
    win_left=-1,
    win_right=-1,
    max_seqlen_q=-1,
    max_seqlen_kv=-1,
    layout_q="BSND",
    layout_kv="BSND",
    layout_out="BSND",
    return_softmax_lse=False,
):
    """Evaluate each packed request on CPU and return both tensors on q.device.

    Metadata and maximum lengths are scheduling hints. The standard causal
    pattern is reconstructed from effective lengths, including cached prefixes.
    """
    if (
        layout_q != "TND"
        or layout_out != "TND"
        or layout_kv not in ("PA_BBND", "PA_BNBD")
        or mask_mode not in (0, 3)
        or sinks is not None
        or win_left != -1
        or win_right != -1
    ):
        raise NotImplementedError(
            "torch_native flash_attn supports TND Q/output, PA_BBND or PA_BNBD KV, "
            "mask modes 0/3, no sinks and default windows"
        )
    if attn_mask is not None:
        mask = attn_mask.detach().cpu()
        if (
            mask_mode != 3
            or mask.ndim != 2
            or not torch.equal(mask, torch.ones_like(mask).triu(1))
        ):
            raise NotImplementedError("Only the standard causal mask is supported")
    if (
        q.dtype not in (torch.float16, torch.bfloat16)
        or k.dtype != q.dtype
        or v.dtype != q.dtype
    ):
        raise ValueError("Q, K and V must share an FP16 or BF16 dtype")
    if q.ndim != 3 or k.ndim != 4 or v.shape[:3] != k.shape[:3] or v.ndim != 4:
        raise ValueError("Expected packed Q and matching four-dimensional KV pages")
    if block_table is None or cu_seqlens_q is None:
        raise ValueError("Paged TND attention requires block_table and cu_seqlens_q")
    if seqused_kv is None and cu_seqlens_kv is None:
        raise ValueError("Provide seqused_kv or cu_seqlens_kv")
    if block_table.ndim != 2 or block_table.dtype not in (torch.int32, torch.int64):
        raise ValueError("block_table must be an integer matrix")
    for lengths in (cu_seqlens_q, cu_seqlens_kv, seqused_q, seqused_kv):
        if lengths is not None and (
            lengths.ndim != 1 or lengths.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("Sequence lengths must be integer vectors")
    if layout_kv == "PA_BNBD":
        k, v = k.transpose(1, 2), v.transpose(1, 2)
    num_pages, page_size, kv_heads, dim = k.shape
    if not page_size or not kv_heads or q.shape[1] % kv_heads or q.shape[-1] != dim:
        raise ValueError("Invalid page size, GQA head counts or Q/K dimensions")

    boundaries = cu_seqlens_q.detach().cpu()
    q_lengths = boundaries.diff() if seqused_q is None else seqused_q.detach().cpu()
    kv_lengths = (
        seqused_kv.detach().cpu()
        if seqused_kv is not None
        else cu_seqlens_kv.detach().cpu().diff()
    )
    batch = block_table.shape[0]
    if (
        boundaries.shape != (batch + 1,)
        or q_lengths.shape != (batch,)
        or kv_lengths.shape != (batch,)
        or boundaries[0] != 0
        or boundaries[-1] != q.shape[0]
        or (q_lengths < 0).any()
        or (q_lengths > boundaries.diff()).any()
        or (kv_lengths < 0).any()
    ):
        raise ValueError("Invalid batch, packed query boundaries or sequence lengths")

    query = q.detach().cpu().float()
    key, value = k.detach().cpu(), v.detach().cpu()
    pages = block_table.detach().cpu().long()
    output = query.new_zeros((*q.shape[:2], v.shape[-1]), dtype=q.dtype)
    lse = query.new_full((q.shape[1], q.shape[0]), torch.inf)
    for i, (q_len, kv_len) in enumerate(zip(q_lengths.tolist(), kv_lengths.tolist())):
        if not q_len or not kv_len:
            continue
        count = (kv_len + page_size - 1) // page_size
        ids = pages[i, :count]
        if ids.numel() != count or (ids < 0).any() or (ids >= num_pages).any():
            raise ValueError("Missing or invalid KV page ID")
        # Fully masked leading queries keep the zero output and +inf LSE.
        skip = max(q_len - kv_len, 0) if mask_mode == 3 else 0
        start = boundaries[i].item()
        rows = slice(start + skip, start + q_len)
        result, request_lse = _attention(
            query[rows],
            key[ids].flatten(0, 1)[:kv_len].float(),
            value[ids].flatten(0, 1)[:kv_len].float(),
            softmax_scale,
            mask_mode == 3,
        )
        output[rows] = result
        lse[:, rows] = request_lse
    if not return_softmax_lse:
        lse = query.new_empty(0)
    return output.to(q.device), lse.to(q.device)
