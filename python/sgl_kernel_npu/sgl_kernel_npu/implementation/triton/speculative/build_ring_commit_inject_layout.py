import torch
import triton
import triton.language as tl

_BLOCK_R = 16
_MAX_BLOCK_C = 64


@triton.jit(do_not_specialize=["ring_stride", "stride", "bs"])
def _ring_commit_inject_layout_kernel(
    slots_ptr,
    positions_base_ptr,
    block_pos_offsets_ptr,
    commit_lens_ptr,
    swa_loc_ptr,
    positions_ptr,
    ring_stride,
    stride,
    bs,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
    PRECOMPUTED_POSITIONS: tl.constexpr = False,
    IS_POW2_RING: tl.constexpr = False,
):
    r = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    r_mask = r < bs
    c_mask = c < stride
    mask = r_mask[:, None] & c_mask[None, :]
    offs = r[:, None] * stride + c[None, :]

    if PRECOMPUTED_POSITIONS:
        pos = tl.load(positions_base_ptr + offs, mask=mask, other=0).to(tl.int64)
        slot = tl.load(slots_ptr + offs, mask=mask, other=0).to(tl.int64)
    else:
        prefix = tl.load(positions_base_ptr + r, mask=r_mask, other=0).to(tl.int64)
        pos_off = tl.load(block_pos_offsets_ptr + c, mask=c_mask, other=0).to(tl.int64)
        slot = tl.load(slots_ptr + r, mask=r_mask, other=0).to(tl.int64)[:, None]
        pos = prefix[:, None] + pos_off[None, :]

    commit_len = tl.load(commit_lens_ptr + r, mask=r_mask, other=0).to(tl.int64)
    committed = mask & (c[None, :].to(tl.int64) < commit_len[:, None])

    if IS_POW2_RING:
        ring_offset = pos & (ring_stride - 1)
    else:
        ring_offset = pos % ring_stride
        # Match torch.remainder for negative sentinel positions without int64 tl.where.
        ring_offset = ring_offset + (ring_offset < 0).to(tl.int64) * ring_stride
    loc = slot * ring_stride + ring_offset
    swa = tl.where(committed, loc.to(tl.int32), -1)
    tl.store(swa_loc_ptr + offs, swa, mask=mask)
    if not PRECOMPUTED_POSITIONS:
        tl.store(positions_ptr + offs, pos, mask=mask)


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
    """Compute per-request SWA ring commit-inject locations in one Triton launch.

    Supports two modes:
    - Standard mode (``positions is None``): derives token positions from
      ``prefix_lens[r] + block_pos_offsets[c]`` and returns ``(swa_loc, positions)``
      with dtypes ``(int32, int64)`` and shape ``[B * stride]``.
    - Precomputed mode (``positions is not None``): reads staged per-token
      ``positions`` and ``state_slots`` directly without rewriting ``positions``,
      returning ``(swa_loc, positions)``.
    """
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
        if req_pool_indices is None or prefix_lens is None or block_pos_offsets is None:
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
        if tensor.device != device or tensor.device.type != "npu":
            raise ValueError("inputs must be on the same NPU device")

    swa_loc = torch.empty((n,), dtype=torch.int32, device=device)
    if precomputed:
        if n == 0:
            return swa_loc, positions
        block_c = min(triton.next_power_of_2(stride_i), _MAX_BLOCK_C)
        is_pow2_ring = (ring_stride_i & (ring_stride_i - 1)) == 0
        grid = (triton.cdiv(bs, _BLOCK_R), triton.cdiv(stride_i, block_c))
        positions_c = positions.contiguous()
        _ring_commit_inject_layout_kernel[grid](
            state_slots.contiguous(),
            positions_c,
            positions_c,
            commit_lens.contiguous(),
            swa_loc,
            positions_c,
            ring_stride_i,
            stride_i,
            bs,
            BLOCK_R=_BLOCK_R,
            BLOCK_C=block_c,
            PRECOMPUTED_POSITIONS=True,
            IS_POW2_RING=is_pow2_ring,
        )
        return swa_loc, positions

    out_positions = torch.empty((n,), dtype=torch.int64, device=device)
    if n == 0:
        return swa_loc, out_positions
    block_c = min(triton.next_power_of_2(stride_i), _MAX_BLOCK_C)
    is_pow2_ring = (ring_stride_i & (ring_stride_i - 1)) == 0
    grid = (triton.cdiv(bs, _BLOCK_R), triton.cdiv(stride_i, block_c))
    _ring_commit_inject_layout_kernel[grid](
        req_pool_indices.contiguous(),
        prefix_lens.contiguous(),
        block_pos_offsets[:stride_i].contiguous(),
        commit_lens.contiguous(),
        swa_loc,
        out_positions,
        ring_stride_i,
        stride_i,
        bs,
        BLOCK_R=_BLOCK_R,
        BLOCK_C=block_c,
        PRECOMPUTED_POSITIONS=False,
        IS_POW2_RING=is_pow2_ring,
    )
    return swa_loc, out_positions
