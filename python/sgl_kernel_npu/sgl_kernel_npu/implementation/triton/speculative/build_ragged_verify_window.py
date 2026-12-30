import torch
import triton
import triton.language as tl

_BLOCK_T = 32
_BLOCK_BS = 256


@triton.jit(
    do_not_specialize=[
        "req_to_token_stride",
        "draft_block_ids_stride",
        "draft_tokens_stride",
        "num_rows",
        "bs",
        "n",
        "width",
    ]
)
def _ragged_verify_window_kernel(
    verify_lens_ptr,
    prefix_lens_ptr,
    req_pool_indices_ptr,
    req_to_token_ptr,
    req_to_token_stride,
    draft_block_ids_ptr,
    draft_block_ids_stride,
    draft_tokens_ptr,
    draft_tokens_stride,
    positions_ptr,
    cache_loc_ptr,
    verify_ids_ptr,
    window_index_ptr,
    num_rows,
    bs,
    n,
    width,
    BLOCK_T: tl.constexpr,
    BLOCK_BS: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    mask = offs < n
    req = tl.zeros([BLOCK_T], dtype=tl.int32)
    start = tl.zeros([BLOCK_T], dtype=tl.int32)
    total = 0
    for row0 in range(0, num_rows, BLOCK_BS):
        rows = row0 + tl.arange(0, BLOCK_BS)
        lens = tl.load(verify_lens_ptr + rows, mask=rows < num_rows, other=0)
        lens = lens.to(tl.int32)
        incl = total + tl.cumsum(lens, axis=0)
        before = incl[None, :] <= offs[:, None]
        req += tl.sum(before.to(tl.int32), axis=1)
        start += tl.sum(tl.where(before, lens[None, :], 0), axis=1)
        total += tl.sum(lens, axis=0)
    valid = mask & (offs < total)
    safe_req = tl.minimum(req, bs - 1)
    within = tl.where(valid, offs - start, 0)
    prefix = tl.load(prefix_lens_ptr + safe_req, mask=mask, other=0).to(tl.int64)
    pool_row = tl.load(req_pool_indices_ptr + safe_req, mask=mask, other=0).to(tl.int64)
    cache_loc = tl.load(
        req_to_token_ptr + pool_row * req_to_token_stride + prefix + within,
        mask=valid,
        other=0,
    )
    anchor = tl.load(
        draft_block_ids_ptr + safe_req.to(tl.int64) * draft_block_ids_stride,
        mask=mask,
        other=0,
    )
    draft = tl.load(
        draft_tokens_ptr
        + safe_req.to(tl.int64) * draft_tokens_stride
        + tl.maximum(within - 1, 0),
        mask=mask,
        other=0,
    )
    # Use arithmetic selection to avoid int64 tl.where predicate-width mismatch
    # in the NPU Triton compiler.
    is_anchor = (within == 0).to(tl.int64)
    verify_id = is_anchor * anchor.to(tl.int64) + (1 - is_anchor) * draft.to(tl.int64)
    tl.store(positions_ptr + offs, tl.where(valid, prefix + within, 0), mask=mask)
    tl.store(
        cache_loc_ptr + offs, tl.where(valid, cache_loc.to(tl.int64), 0), mask=mask
    )
    tl.store(verify_ids_ptr + offs, tl.where(valid, verify_id, 0), mask=mask)
    tl.store(
        window_index_ptr + offs,
        tl.where(valid, safe_req.to(tl.int64) * width + within, -1),
        mask=mask,
    )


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
    """Pack ragged DSpark target-verify windows into flat NPU buffers.

    Returns ``(positions, verify_cache_loc, verify_ids, window_index)``, each
    an ``int64`` tensor of shape ``[padded_total]`` on ``verify_lens.device``.
    Padded tail lanes past ``sum(verify_lens)`` are zero-filled for positions,
    cache locations, and verify IDs, and ``-1`` for ``window_index``.
    """
    if padded_total < 0:
        raise ValueError("padded_total must be nonnegative")
    if verify_num_draft_tokens < 1:
        raise ValueError("verify_num_draft_tokens must be >= 1")
    if verify_lens.ndim != 1 or prefix_lens.ndim != 1 or req_pool_indices.ndim != 1:
        raise ValueError("verify_lens, prefix_lens, and req_pool_indices must be 1D")
    bs = int(verify_lens.shape[0])
    if prefix_lens.shape != (bs,) or req_pool_indices.shape != (bs,):
        raise ValueError("prefix_lens and req_pool_indices must match verify_lens")
    if req_to_token.ndim != 2 or req_to_token.stride(1) != 1:
        raise ValueError("req_to_token must be 2D with unit inner stride")
    if draft_block_ids.ndim != 2 or draft_block_ids.shape[0] != bs:
        raise ValueError("draft_block_ids must have shape [bs, cols]")
    if draft_block_ids.shape[1] < 1:
        raise ValueError("draft_block_ids must have at least 1 column")
    if draft_tokens.ndim != 2 or draft_tokens.shape[0] != bs:
        raise ValueError("draft_tokens must have shape [bs, cols]")
    if draft_tokens.shape[1] > 0 and draft_tokens.stride(1) != 1:
        raise ValueError("draft_tokens must have unit inner stride")

    device = verify_lens.device
    for tensor in (
        verify_lens,
        prefix_lens,
        req_pool_indices,
        req_to_token,
        draft_block_ids,
        draft_tokens,
    ):
        if tensor.dtype not in (torch.int32, torch.int64):
            raise ValueError("inputs must have dtype int32 or int64")
        if tensor.device != device or tensor.device.type != "npu":
            raise ValueError("inputs must be on the same NPU device")

    if padded_total == 0:
        empty = torch.empty((0,), dtype=torch.int64, device=device)
        return empty, empty.clone(), empty.clone(), empty.clone()
    if bs == 0:
        zeros = torch.zeros((padded_total,), dtype=torch.int64, device=device)
        window_index = torch.full((padded_total,), -1, dtype=torch.int64, device=device)
        return zeros, zeros.clone(), zeros.clone(), window_index

    verify_lens_c = verify_lens.contiguous()
    prefix_lens_c = prefix_lens.contiguous()
    req_pool_indices_c = req_pool_indices.contiguous()
    # When verify_num_draft_tokens == 1, draft_tokens may have 0 columns; pass
    # a 1-column dummy view so the unmasked anchor-row load never dereferences
    # an empty allocation.
    draft_tokens_arg = (
        draft_tokens
        if draft_tokens.shape[1] > 0
        else torch.zeros((bs, 1), dtype=draft_tokens.dtype, device=device)
    )

    positions = torch.empty(padded_total, dtype=torch.int64, device=device)
    verify_cache_loc = torch.empty_like(positions)
    verify_ids = torch.empty_like(positions)
    window_index = torch.empty_like(positions)
    _ragged_verify_window_kernel[(triton.cdiv(padded_total, _BLOCK_T),)](
        verify_lens_c,
        prefix_lens_c,
        req_pool_indices_c,
        req_to_token,
        req_to_token.stride(0),
        draft_block_ids,
        draft_block_ids.stride(0),
        draft_tokens_arg,
        draft_tokens_arg.stride(0),
        positions,
        verify_cache_loc,
        verify_ids,
        window_index,
        bs,
        bs,
        padded_total,
        verify_num_draft_tokens,
        BLOCK_T=_BLOCK_T,
        BLOCK_BS=_BLOCK_BS,
    )
    return positions, verify_cache_loc, verify_ids, window_index
