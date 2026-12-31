"""Public build_dspark_draft_metadata operator and backend registration."""

import torch

from ..utils.registry import get_impl_by_name, register_impl, register_operator

_triton_fn = None
_torch_native_fn = None


@register_impl("speculative.build_dspark_draft_metadata", "auto")
@register_impl("speculative.build_dspark_draft_metadata", "triton")
def _triton_impl(**kwargs):
    global _triton_fn
    if _triton_fn is None:
        from ...implementation.triton.speculative.build_dspark_draft_metadata import (
            build_dspark_draft_metadata,
        )

        _triton_fn = build_dspark_draft_metadata
    return _triton_fn(**kwargs)


@register_impl("speculative.build_dspark_draft_metadata", "torch_native")
def _torch_native_impl(**kwargs):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.speculative.build_dspark_draft_metadata import (
            build_dspark_draft_metadata,
        )

        _torch_native_fn = build_dspark_draft_metadata
    return _torch_native_fn(**kwargs)


def _validate_inputs(
    *,
    positions,
    seq_lens,
    final_lens,
    req_pool,
    start_pos,
    seqused,
    actual_kv,
    sparse_indices,
    sparse_lengths,
    swa_loc,
    page_table,
    num_reqs,
    window,
    draft_width,
    ring,
    page_size,
    valid_from,
):
    draft_width_i = int(draft_width)
    window_i = int(window)
    ring_i = int(ring)
    page_size_i = int(page_size)
    num_reqs_i = int(num_reqs)
    if (
        draft_width_i <= 0
        or window_i < 0
        or ring_i <= 0
        or page_size_i <= 0
        or ring_i % page_size_i != 0
    ):
        raise ValueError(
            "draft_width, ring, and page_size must be > 0, window must be >= 0, "
            "and ring must be divisible by page_size"
        )
    t = int(positions.numel())
    if positions.ndim != 1 or t % draft_width_i != 0:
        raise ValueError("positions must be 1D with length divisible by draft_width")
    if t > 65535:
        raise ValueError(
            f"positions length {t} exceeds Ascend Triton 1D grid limit 65535"
        )
    bs = t // draft_width_i
    if not (0 <= num_reqs_i <= bs):
        raise ValueError(f"num_reqs must be in [0, {bs}], got {num_reqs_i}")
    if (
        seq_lens.ndim != 1
        or final_lens.ndim != 1
        or req_pool.ndim != 1
        or seq_lens.numel() != bs
        or final_lens.numel() != bs
        or req_pool.numel() != bs
    ):
        raise ValueError(
            f"seq_lens, final_lens, and req_pool must be 1D of length {bs}"
        )
    if valid_from is not None and valid_from.ndim != 1:
        raise ValueError("valid_from must be 1D")
    inputs = (positions, seq_lens, final_lens, req_pool, valid_from)
    if any(x is not None and x.dtype not in (torch.int32, torch.int64) for x in inputs):
        raise ValueError("input tensors must have dtype int32 or int64")
    outs = (start_pos, seqused, actual_kv, sparse_indices, sparse_lengths, page_table)
    if any(x.dtype != torch.int32 for x in outs) or swa_loc.dtype != torch.int64:
        raise ValueError("output buffers must be int32 (and swa_loc int64)")
    for name, buf, min_rows in (
        ("start_pos", start_pos, bs),
        ("seqused", seqused, bs),
        ("actual_kv", actual_kv, bs),
        ("swa_loc", swa_loc, t),
    ):
        if buf.ndim != 1 or buf.shape[0] < min_rows or not buf.is_contiguous():
            raise ValueError(
                f"{name} must be contiguous 1D with at least {min_rows} elements"
            )
    min_sparse_width = window_i + draft_width_i
    if (
        sparse_indices.ndim not in (2, 3)
        or (sparse_indices.ndim == 3 and sparse_indices.shape[1] != 1)
        or sparse_indices.shape[0] < t
        or sparse_indices.shape[-1] < min_sparse_width
        or not sparse_indices.is_contiguous()
    ):
        raise ValueError(
            f"sparse_indices must be contiguous [>= {t}, (1,) W>={min_sparse_width}], "
            f"got {tuple(sparse_indices.shape)}"
        )
    if (
        sparse_lengths.ndim not in (1, 2)
        or (sparse_lengths.ndim == 2 and sparse_lengths.shape[1] != 1)
        or sparse_lengths.shape[0] < t
        or not sparse_lengths.is_contiguous()
    ):
        raise ValueError(
            f"sparse_lengths must be contiguous [>= {t}(, 1)], "
            f"got {tuple(sparse_lengths.shape)}"
        )
    if (
        page_table.ndim != 2
        or page_table.shape[0] < bs
        or page_table.shape[1] <= 0
        or page_table.stride(1) != 1
    ):
        raise ValueError(
            f"page_table must be 2D [>= {bs}, P>0] with unit last-dim stride, "
            f"got shape={tuple(page_table.shape)} stride={page_table.stride()}"
        )


@register_operator("speculative.build_dspark_draft_metadata")
def build_dspark_draft_metadata(
    *,
    positions,
    seq_lens,
    final_lens,
    req_pool,
    start_pos,
    seqused,
    actual_kv,
    sparse_indices,
    sparse_lengths,
    swa_loc,
    page_table,
    num_reqs,
    window,
    draft_width,
    ring,
    page_size,
    valid_from=None,
    impl="auto",
):
    """The default impl="auto" selects Triton.

    Build DSpark SWA-ring draft replay metadata in place in a single
    graph-capturable launch.

    Updates seven persistent output buffers in place so NPUGraph capture and
    replay can bind fixed addresses: ``start_pos``, ``seqused``, ``actual_kv``,
    ``sparse_indices``, ``sparse_lengths``, ``swa_loc``, and ``page_table``.

    Args:
        positions (torch.Tensor): Flattened token positions of shape
            ``[B * draft_width]`` with dtype int32 or int64.
        seq_lens (torch.Tensor): Per-request prefix lengths of shape ``[B]``
            with dtype int32 or int64.
        final_lens (torch.Tensor): Per-request final lengths (prefix + draft
            block) of shape ``[B]`` with dtype int32 or int64.
        req_pool (torch.Tensor): Per-request state pool slot indices of shape
            ``[B]`` with dtype int32 or int64.
        start_pos (torch.Tensor): Output buffer of shape ``[>= B]`` and dtype
            int32 receiving per-request start positions (``seq_lens``).
        seqused (torch.Tensor): Output buffer of shape ``[>= B]`` and dtype
            int32 receiving per-request draft query lengths (``draft_width``
            for live requests where ``final_lens > draft_width``, else ``0``).
        actual_kv (torch.Tensor): Output buffer of shape ``[>= B]`` and dtype
            int32 receiving per-request clamped KV lengths (``>= 1``).
        sparse_indices (torch.Tensor): Contiguous output buffer of shape
            ``[>= B * draft_width, 1, sparse_width]`` or
            ``[>= B * draft_width, sparse_width]`` and dtype int32 receiving
            wrapped SWA-ring sparse KV indices (``-1`` past valid length, with
            column 0 set to ``0`` on zero-length / padded rows).
        sparse_lengths (torch.Tensor): Contiguous output buffer of shape
            ``[>= B * draft_width, 1]`` or ``[>= B * draft_width]`` and dtype
            int32 receiving per-row valid sparse KV lengths.
        swa_loc (torch.Tensor): Contiguous output buffer of shape
            ``[>= B * draft_width]`` and dtype int64 receiving per-token SWA
            ring slot locations (``slot * ring + pos % ring``).
        page_table (torch.Tensor): Output buffer of shape
            ``[>= B, page_cols]`` (unit inner stride) and dtype int32; rows
            ``[0, num_reqs)`` are populated with per-request fixed ring page
            indices while rows ``>= num_reqs`` are left untouched.
        num_reqs (int): Number of active (non-padding) requests
            (``0 <= num_reqs <= B``).
        window (int): SWA sliding-window size (``>= 0``).
        draft_width (int): Number of draft tokens per request (``> 0``).
        ring (int): Per-request SWA ring capacity in tokens (``> 0``, divisible
            by ``page_size``).
        page_size (int): KV cache page size in tokens (``> 0``).
        valid_from (torch.Tensor | None): Optional 1D tensor indexed by
            ``req_pool`` slots specifying the earliest valid prefix token per
            slot. Defaults to ``None``.
        impl (str): Implementation name: ``"auto"``, ``"triton"``, or
            ``"torch_native"``. Defaults to ``"auto"``.

    Returns:
        None: All seven output buffers are updated in place.
    """
    _validate_inputs(
        positions=positions,
        seq_lens=seq_lens,
        final_lens=final_lens,
        req_pool=req_pool,
        start_pos=start_pos,
        seqused=seqused,
        actual_kv=actual_kv,
        sparse_indices=sparse_indices,
        sparse_lengths=sparse_lengths,
        swa_loc=swa_loc,
        page_table=page_table,
        num_reqs=num_reqs,
        window=window,
        draft_width=draft_width,
        ring=ring,
        page_size=page_size,
        valid_from=valid_from,
    )
    return get_impl_by_name("speculative.build_dspark_draft_metadata", impl)(
        positions=positions,
        seq_lens=seq_lens,
        final_lens=final_lens,
        req_pool=req_pool,
        start_pos=start_pos,
        seqused=seqused,
        actual_kv=actual_kv,
        sparse_indices=sparse_indices,
        sparse_lengths=sparse_lengths,
        swa_loc=swa_loc,
        page_table=page_table,
        num_reqs=num_reqs,
        window=window,
        draft_width=draft_width,
        ring=ring,
        page_size=page_size,
        valid_from=valid_from,
    )
