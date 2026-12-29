"""Public build_dspark_draft_metadata operator and backend registration."""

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
