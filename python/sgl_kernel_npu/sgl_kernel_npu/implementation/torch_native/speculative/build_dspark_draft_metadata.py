import torch


def build_dspark_draft_metadata(
    *,
    positions: torch.Tensor,
    seq_lens: torch.Tensor,
    final_lens: torch.Tensor,
    req_pool: torch.Tensor,
    start_pos: torch.Tensor,
    seqused: torch.Tensor,
    actual_kv: torch.Tensor,
    sparse_indices: torch.Tensor,
    sparse_lengths: torch.Tensor,
    swa_loc: torch.Tensor,
    page_table: torch.Tensor,
    num_reqs: int,
    window: int,
    draft_width: int,
    ring: int,
    page_size: int,
    valid_from: torch.Tensor | None = None,
) -> None:
    """Reference PyTorch implementation of build_dspark_draft_metadata."""
    draft_width_i = int(draft_width)
    window_i = int(window)
    ring_i = int(ring)
    page_size_i = int(page_size)
    num_reqs_i = int(num_reqs)

    if (
        draft_width_i <= 0
        or ring_i <= 0
        or page_size_i <= 0
        or ring_i % page_size_i != 0
    ):
        raise ValueError(
            "draft_width, ring, and page_size must be > 0 and ring must be "
            "divisible by page_size"
        )

    t = int(positions.numel())
    if t == 0:
        return
    if int(sparse_indices.shape[0]) < t:
        raise ValueError(
            "sparse_indices capacity mismatch: "
            f"positions={t} sparse={tuple(sparse_indices.shape)}"
        )

    bs = t // draft_width_i
    device = positions.device

    pos_i64 = positions.to(torch.int64)
    seq_i32 = seq_lens.to(torch.int32)
    seq_i64 = seq_lens.to(torch.int64)
    final_i64 = final_lens.to(torch.int64)
    slot_i64 = req_pool.to(torch.int64)

    live = final_i64 > draft_width_i
    start_pos[:bs].copy_(seq_i32)
    seqused[:bs].copy_(
        torch.where(
            live,
            torch.full_like(final_i64, draft_width_i),
            torch.zeros_like(final_i64),
        ).to(torch.int32)
    )
    attn = torch.where(live, final_i64, seq_i32.to(torch.int64)).clamp_min(1)
    actual_kv[:bs].copy_(attn.to(torch.int32))

    slot_per_row = slot_i64.view(bs, 1).expand(bs, draft_width_i).reshape(t)
    swa_loc[:t].copy_(slot_per_row * ring_i + torch.remainder(pos_i64, ring_i))

    page_cols = int(page_table.shape[1])
    ring_pages = ring_i // page_size_i
    if num_reqs_i > 0:
        q = torch.arange(page_cols, dtype=torch.int64, device=device)
        pt = slot_i64[:num_reqs_i].to(torch.int32).unsqueeze(
            1
        ) * ring_pages + torch.remainder(q, ring_pages).to(torch.int32).unsqueeze(0)
        page_table[:num_reqs_i].copy_(pt)

    req_idx = torch.arange(bs, dtype=torch.int64, device=device)
    raw = req_idx < num_reqs_i
    prefix = torch.where(raw, seq_i64, torch.zeros_like(seq_i64))
    start = (prefix - window_i).clamp_min(0)
    if valid_from is not None and num_reqs_i > 0:
        safe_slot = torch.where(raw, slot_i64, torch.zeros_like(slot_i64))
        vf = torch.where(
            raw, valid_from.to(torch.int64)[safe_slot], torch.zeros_like(prefix)
        )
        start = torch.maximum(start, vf)
    window_len = (prefix - start).clamp_min(0)
    length = torch.where(
        raw & (prefix > 0), window_len + draft_width_i, torch.zeros_like(window_len)
    )

    sparse_width = int(sparse_indices.shape[-1])
    cols = torch.arange(sparse_width, dtype=torch.int64, device=device).unsqueeze(0)
    p = torch.where(
        cols < window_len.unsqueeze(1),
        start.unsqueeze(1) + cols,
        prefix.unsqueeze(1) + cols - window_len.unsqueeze(1),
    )
    p = torch.remainder(p, ring_i)
    out = torch.where(cols < length.unsqueeze(1), p, torch.full_like(p, -1))
    out = torch.where(
        (length.unsqueeze(1) == 0) & (cols == 0), torch.zeros_like(out), out
    )

    out_rows = (
        out.to(torch.int32)
        .unsqueeze(1)
        .expand(bs, draft_width_i, sparse_width)
        .reshape(t, sparse_width)
    )
    len_rows = length.to(torch.int32).unsqueeze(1).expand(bs, draft_width_i).reshape(t)

    sparse_indices_2d = sparse_indices.view(-1, sparse_width)
    sparse_indices_2d[:t].copy_(out_rows)
    sparse_lengths_1d = sparse_lengths.view(-1)
    sparse_lengths_1d[:t].copy_(len_rows)
