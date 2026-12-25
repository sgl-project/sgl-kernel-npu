import torch


def build_ring_commit_inject_layout_triton(
    *,
    commit_lens: torch.Tensor,
    stride: int,
    ring_stride: int,
    req_pool_indices: torch.Tensor | None = None,
    prefix_lens: torch.Tensor | None = None,
    block_pos_offsets: torch.Tensor | None = None,
    state_slots: torch.Tensor | None = None,
    positions: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    ring_stride_i = int(ring_stride)
    stride_i = int(stride)
    if ring_stride_i <= 0:
        raise ValueError("ring_stride must be > 0")
    if stride_i < 0:
        raise ValueError("stride must be >= 0")
    if commit_lens.ndim != 1:
        raise ValueError("commit_lens must be 1D")

    bs = int(commit_lens.shape[0])
    n = bs * stride_i
    device = commit_lens.device
    precomputed = positions is not None

    if precomputed:
        if state_slots is None:
            raise ValueError("state_slots is required when positions is provided")
        if any(
            t is not None for t in (req_pool_indices, prefix_lens, block_pos_offsets)
        ):
            raise ValueError(
                "req_pool_indices, prefix_lens, and block_pos_offsets must be None "
                "when positions is provided"
            )
        if positions.ndim != 1 or state_slots.ndim != 1:
            raise ValueError("positions and state_slots must be 1D")
        if positions.shape != (n,) or state_slots.shape != (n,):
            raise ValueError(
                f"positions and state_slots must have shape ({n},), "
                f"got {tuple(positions.shape)} and {tuple(state_slots.shape)}"
            )
        tensors = (commit_lens, positions, state_slots)
    else:
        if state_slots is not None:
            raise ValueError("state_slots must be None when positions is None")
        if (
            req_pool_indices is None
            or prefix_lens is None
            or block_pos_offsets is None
        ):
            raise ValueError(
                "req_pool_indices, prefix_lens, and block_pos_offsets are required "
                "when positions is None"
            )
        if (
            req_pool_indices.ndim != 1
            or prefix_lens.ndim != 1
            or block_pos_offsets.ndim != 1
        ):
            raise ValueError(
                "req_pool_indices, prefix_lens, and block_pos_offsets must be 1D"
            )
        if req_pool_indices.shape != (bs,) or prefix_lens.shape != (bs,):
            raise ValueError(
                "req_pool_indices and prefix_lens must match commit_lens shape"
            )
        if n > 0 and block_pos_offsets.shape[0] < stride_i:
            raise ValueError("block_pos_offsets must have at least stride elements")
        tensors = (commit_lens, req_pool_indices, prefix_lens, block_pos_offsets)

    for tensor in tensors:
        if tensor.dtype not in (torch.int32, torch.int64):
            raise ValueError("inputs must have dtype int32 or int64")
        if tensor.device != device:
            raise ValueError("inputs must be on the same device")

    if n == 0:
        empty_swa = torch.empty((0,), dtype=torch.int32, device=device)
        if precomputed:
            return empty_swa, positions
        return empty_swa, torch.empty((0,), dtype=torch.int64, device=device)

    if precomputed:
        pos_i64 = positions.to(torch.int64)
        slot_i64 = state_slots.to(torch.int64)
        out_positions = positions
    else:
        positions_2d = prefix_lens.to(torch.int64).unsqueeze(1) + block_pos_offsets[
            :stride_i
        ].to(torch.int64)
        pos_i64 = positions_2d.reshape(-1)
        slot_i64 = (
            req_pool_indices.to(torch.int64).view(-1, 1).expand(bs, stride_i).reshape(-1)
        )
        out_positions = pos_i64

    ring_offset = torch.remainder(pos_i64, ring_stride_i)
    loc = slot_i64 * ring_stride_i + ring_offset
    col = torch.arange(stride_i, dtype=torch.int64, device=device).view(1, -1)
    committed = (col < commit_lens.to(torch.int64).view(-1, 1)).reshape(-1)
    swa_loc = torch.where(committed, loc, torch.full_like(loc, -1)).to(torch.int32)
    return swa_loc, out_positions
