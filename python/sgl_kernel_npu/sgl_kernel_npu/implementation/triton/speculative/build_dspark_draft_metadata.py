import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["RAW_ROWS", "RAW_REQ", "PAGE_STRIDE"])
def _dspark_draft_metadata_kernel(
    Positions,
    SeqLens,
    FinalLens,
    ReqPool,
    ValidFrom,
    StartPos,
    Seqused,
    ActualKv,
    SparseIndices,
    SparseLengths,
    SwaLoc,
    PageTable,
    RAW_ROWS,
    RAW_REQ,
    PAGE_STRIDE,
    SPARSE_WIDTH: tl.constexpr,
    SPARSE_P2: tl.constexpr,
    DRAFT_WIDTH: tl.constexpr,
    WINDOW: tl.constexpr,
    HAS_VALID_FROM: tl.constexpr,
    RING: tl.constexpr,
    RING_PAGES: tl.constexpr,
    PAGE_COLS: tl.constexpr,
    PAGE_P2: tl.constexpr,
    IS_POW2_RING: tl.constexpr,
    IS_POW2_RING_PAGES: tl.constexpr,
):
    row = tl.program_id(0)
    request = row // DRAFT_WIDTH
    j = row - request * DRAFT_WIDTH

    pos = tl.load(Positions + row).to(tl.int64)
    final = tl.load(FinalLens + request).to(tl.int64)
    live = final > DRAFT_WIDTH

    # Draft sparse positions wrapped into the per-request SWA ring:
    # prefix window then the draft block.
    raw = row < RAW_ROWS
    prefix = tl.load(SeqLens + request, mask=raw, other=0).to(tl.int64)
    start = tl.maximum(prefix - WINDOW, 0)
    if HAS_VALID_FROM:
        slot = tl.load(ReqPool + request, mask=raw, other=0).to(tl.int64)
        vf = tl.load(ValidFrom + slot, mask=raw, other=0).to(tl.int64)
        start = tl.maximum(start, vf)
    window_len = tl.maximum(prefix - start, 0)
    length = tl.where(raw & (prefix > 0), window_len + DRAFT_WIDTH, 0)
    cols = tl.arange(0, SPARSE_P2)
    p = tl.where(cols < window_len, start + cols, prefix + cols - window_len)
    if IS_POW2_RING:
        p = p & (RING - 1)
    else:
        p = p % RING
    out = tl.where(cols < length, p, -1)
    # Zero-length / padded rows keep a legal first column for sparse attention.
    # Remaining columns stay -1 because attention does not read past length == 0.
    out = tl.where((length == 0) & (cols == 0), 0, out)
    tl.store(
        SparseIndices + row * SPARSE_WIDTH + cols,
        out.to(tl.int32),
        cols < SPARSE_WIDTH,
    )
    tl.store(SparseLengths + row, length.to(tl.int32))

    # Ring row for the SWA slot map: slot * ring + position % ring.
    slot_full = tl.load(ReqPool + request).to(tl.int64)
    if IS_POW2_RING:
        pos_mod = pos & (RING - 1)
    else:
        pos_mod = pos % RING
        pos_mod = pos_mod + (pos_mod < 0).to(tl.int64) * RING
    tl.store(SwaLoc + row, slot_full * RING + pos_mod)

    # Shared per-request scalars and fixed ring page table: only the head row
    # (j == 0) of each request writes them, avoiding duplicate concurrent stores.
    if j == 0:
        live_len = tl.load(SeqLens + request).to(tl.int32)
        tl.store(StartPos + request, live_len)
        tl.store(Seqused + request, tl.where(live, DRAFT_WIDTH, 0).to(tl.int32))
        attn = tl.where(live, final, live_len.to(tl.int64))
        tl.store(ActualKv + request, tl.maximum(attn, 1).to(tl.int32))

        q = tl.arange(0, PAGE_P2)
        if IS_POW2_RING_PAGES:
            q_mod = q & (RING_PAGES - 1)
        else:
            q_mod = q % RING_PAGES
        pt = slot_full.to(tl.int32) * RING_PAGES + q_mod
        pt_mask = (q < PAGE_COLS) & (request < RAW_REQ)
        tl.store(PageTable + request * PAGE_STRIDE + q, pt, pt_mask)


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
    """Build DSpark SWA-ring draft replay metadata in place in one Triton launch."""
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
        if tensor.device != device or tensor.device.type != "npu":
            raise ValueError("all tensors must be on the same NPU device")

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
        if tensor.device != device or tensor.device.type != "npu":
            raise ValueError("all tensors must be on the same NPU device")

    if swa_loc.dtype != torch.int64:
        raise ValueError("swa_loc must have dtype int64")
    if swa_loc.device != device or swa_loc.device.type != "npu":
        raise ValueError("all tensors must be on the same NPU device")

    if t == 0:
        return

    sparse_width = int(sparse_indices.shape[-1])
    page_cols = int(page_table.shape[1])
    ring_pages = ring_i // page_size_i
    raw_rows = num_reqs_i * draft_width_i
    positions_c = positions.contiguous()

    _dspark_draft_metadata_kernel[(t,)](
        positions_c,
        seq_lens.contiguous(),
        final_lens.contiguous(),
        req_pool.contiguous(),
        positions_c if valid_from is None else valid_from.contiguous(),
        start_pos,
        seqused,
        actual_kv,
        sparse_indices,
        sparse_lengths,
        swa_loc,
        page_table,
        raw_rows,
        num_reqs_i,
        int(page_table.stride(0)),
        sparse_width,
        max(2, triton.next_power_of_2(sparse_width)),
        draft_width_i,
        window_i,
        valid_from is not None,
        ring_i,
        ring_pages,
        page_cols,
        max(2, triton.next_power_of_2(page_cols)),
        (ring_i & (ring_i - 1)) == 0,
        (ring_pages & (ring_pages - 1)) == 0,
        num_warps=4,
    )
