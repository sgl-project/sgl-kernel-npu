import torch


def build_ragged_verify_window_triton(
    *,
    verify_lens: torch.Tensor,
    prefix_lens: torch.Tensor,
    req_pool_indices: torch.Tensor,
    req_to_token: torch.Tensor,
    draft_block_ids: torch.Tensor,
    draft_tokens: torch.Tensor,
    padded_total: int,
    verify_num_draft_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if padded_total < 0:
        raise ValueError("padded_total must be nonnegative")
    if verify_num_draft_tokens < 1:
        raise ValueError("verify_num_draft_tokens must be >= 1")
    if verify_lens.ndim != 1 or prefix_lens.ndim != 1 or req_pool_indices.ndim != 1:
        raise ValueError("verify_lens, prefix_lens, and req_pool_indices must be 1D")
    bs = int(verify_lens.shape[0])
    if prefix_lens.shape != (bs,) or req_pool_indices.shape != (bs,):
        raise ValueError("prefix_lens and req_pool_indices must match verify_lens")
    if req_to_token.ndim != 2:
        raise ValueError("req_to_token must be 2D")
    if draft_block_ids.ndim != 2 or draft_block_ids.shape[0] != bs:
        raise ValueError("draft_block_ids must have shape [bs, cols]")
    if draft_block_ids.shape[1] < 1:
        raise ValueError("draft_block_ids must have at least 1 column")
    if draft_tokens.ndim != 2 or draft_tokens.shape[0] != bs:
        raise ValueError("draft_tokens must have shape [bs, cols]")

    device = verify_lens.device
    if padded_total == 0:
        empty = torch.empty((0,), dtype=torch.int64, device=device)
        return empty, empty.clone(), empty.clone(), empty.clone()
    if bs == 0:
        zeros = torch.zeros((padded_total,), dtype=torch.int64, device=device)
        window_index = torch.full((padded_total,), -1, dtype=torch.int64, device=device)
        return zeros, zeros.clone(), zeros.clone(), window_index

    verify_lens_i64 = verify_lens.to(torch.int64)
    ends = torch.cumsum(verify_lens_i64, dim=0)
    starts = ends - verify_lens_i64
    total = ends[-1]

    offs = torch.arange(padded_total, dtype=torch.int64, device=device)
    valid = offs < total
    req = torch.searchsorted(ends, offs, right=True)
    safe_req = req.clamp(max=bs - 1)
    within = torch.where(valid, offs - starts[safe_req], torch.zeros_like(offs))

    prefix = prefix_lens.to(torch.int64)[safe_req]
    pool_row = req_pool_indices.to(torch.int64)[safe_req]
    safe_col = torch.where(valid, prefix + within, torch.zeros_like(offs))
    cache_loc = req_to_token[pool_row, safe_col].to(torch.int64)

    anchor = draft_block_ids[safe_req, 0].to(torch.int64)
    if draft_tokens.shape[1] > 0:
        draft_col = (within - 1).clamp(min=0)
        draft = draft_tokens[safe_req, draft_col].to(torch.int64)
    else:
        draft = torch.zeros_like(anchor)
    verify_id = torch.where(within == 0, anchor, draft)

    zeros = torch.zeros_like(offs)
    positions = torch.where(valid, prefix + within, zeros)
    verify_cache_loc = torch.where(valid, cache_loc, zeros)
    verify_ids = torch.where(valid, verify_id, zeros)
    window_index = torch.where(
        valid,
        safe_req * int(verify_num_draft_tokens) + within,
        torch.full_like(offs, -1),
    )
    return positions, verify_cache_loc, verify_ids, window_index
