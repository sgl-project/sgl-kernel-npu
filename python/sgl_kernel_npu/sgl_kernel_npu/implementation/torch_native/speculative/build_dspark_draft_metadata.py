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

    if draft_width_i <= 0:
        raise ValueError("draft_width must be > 0")
    if window_i < 0:
        raise ValueError("window must be >= 0")
    if ring_i <= 0:
        raise ValueError("ring must be > 0")
    if page_size_i <= 0:
        raise ValueError("page_size must be > 0")
    if ring_i % page_size_i != 0:
        raise ValueError("ring must be divisible by page_size")

    if positions.ndim != 1:
        raise ValueError("positions must be 1D")
    t = int(positions.shape[0])
    if t % draft_width_i != 0:
        raise ValueError("positions length must be divisible by draft_width")
    bs = t // draft_width_i

    if num_reqs_i < 0 or num_reqs_i > bs:
        raise ValueError(f"num_reqs must be in [0, {bs}], got {num_reqs_i}")

    if seq_lens.ndim != 1 or final_lens.ndim != 1 or req_pool.ndim != 1:
        raise ValueError("seq_lens, final_lens, and req_pool must be 1D")
    if seq_lens.shape != (bs,) or final_lens.shape != (bs,) or req_pool.shape != (bs,):
        raise ValueError(f"seq_lens, final_lens, and req_pool must have shape ({bs},)")
    if valid_from is not None and valid_from.ndim != 1:
        raise ValueError("valid_from must be 1D")

    if start_pos.ndim != 1 or seqused.ndim != 1 or actual_kv.ndim != 1:
        raise ValueError("start_pos, seqused, and actual_kv must be 1D")
    if start_pos.shape[0] < bs or seqused.shape[0] < bs or actual_kv.shape[0] < bs:
        raise ValueError(
            f"start_pos, seqused, and actual_kv must have at least {bs} elements"
        )
    if (
        not start_pos.is_contiguous()
        or not seqused.is_contiguous()
        or not actual_kv.is_contiguous()
    ):
        raise ValueError("start_pos, seqused, and actual_kv must be contiguous")

    if sparse_indices.ndim not in (2, 3) or (
        sparse_indices.ndim == 3 and sparse_indices.shape[1] != 1
    ):
        raise ValueError(
            "sparse_indices must have shape [>= T, sparse_width] or "
            "[>= T, 1, sparse_width]"
        )
    if sparse_indices.shape[0] < t or sparse_indices.shape[-1] <= 0:
        raise ValueError(
            f"sparse_indices must have shape [>= {t}, ..., > 0], "
            f"got {tuple(sparse_indices.shape)}"
        )
    if not sparse_indices.is_contiguous():
        raise ValueError("sparse_indices must be contiguous")

    if sparse_lengths.ndim not in (1, 2) or (
        sparse_lengths.ndim == 2 and sparse_lengths.shape[1] != 1
    ):
        raise ValueError("sparse_lengths must have shape [>= T] or [>= T, 1]")
    if sparse_lengths.shape[0] < t or not sparse_lengths.is_contiguous():
        raise ValueError(f"sparse_lengths must be contiguous with at least {t} rows")

    if swa_loc.ndim != 1 or swa_loc.shape[0] < t or not swa_loc.is_contiguous():
        raise ValueError(f"swa_loc must be contiguous 1D with at least {t} elements")

    if page_table.ndim != 2 or page_table.shape[0] < bs or page_table.shape[1] <= 0:
        raise ValueError(
            f"page_table must have shape [>= {bs}, > 0], got {tuple(page_table.shape)}"
        )
    if page_table.stride(1) != 1:
        raise ValueError("page_table must have unit stride along the last dimension")

    device = positions.device
    read_tensors = [positions, seq_lens, final_lens, req_pool]
    if valid_from is not None:
        read_tensors.append(valid_from)
    for tensor in read_tensors:
        if tensor.dtype not in (torch.int32, torch.int64):
            raise ValueError("input tensors must have dtype int32 or int64")
        if tensor.device != device:
            raise ValueError("all tensors must be on the same device")

    for name, tensor in (
        ("start_pos", start_pos),
        ("seqused", seqused),
        ("actual_kv", actual_kv),
        ("sparse_indices", sparse_indices),
        ("sparse_lengths", sparse_lengths),
        ("page_table", page_table),
    ):
        if tensor.dtype != torch.int32:
            raise ValueError(f"{name} must have dtype int32")
        if tensor.device != device:
            raise ValueError("all tensors must be on the same device")

    if swa_loc.dtype != torch.int64:
        raise ValueError("swa_loc must have dtype int64")
    if swa_loc.device != device:
        raise ValueError("all tensors must be on the same device")

    if t == 0:
        return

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
