"""Public build_ring_commit_inject_layout_triton operator and backend registration."""

from ..utils.registry import get_impl_by_name, register_impl, register_operator

_triton_fn = None
_torch_native_fn = None


@register_impl("speculative.build_ring_commit_inject_layout_triton", "auto")
@register_impl("speculative.build_ring_commit_inject_layout_triton", "triton")
def _triton_impl(**kwargs):
    global _triton_fn
    if _triton_fn is None:
        from ...implementation.triton.speculative.build_ring_commit_inject_layout import (
            build_ring_commit_inject_layout_triton,
        )

        _triton_fn = build_ring_commit_inject_layout_triton
    return _triton_fn(**kwargs)


@register_impl("speculative.build_ring_commit_inject_layout_triton", "torch_native")
def _torch_native_impl(**kwargs):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.speculative.build_ring_commit_inject_layout import (
            build_ring_commit_inject_layout_triton,
        )

        _torch_native_fn = build_ring_commit_inject_layout_triton
    return _torch_native_fn(**kwargs)


@register_operator("speculative.build_ring_commit_inject_layout_triton")
def build_ring_commit_inject_layout_triton(
    *,
    commit_lens,
    stride,
    ring_stride,
    req_pool_indices=None,
    prefix_lens=None,
    block_pos_offsets=None,
    state_slots=None,
    positions=None,
    impl="auto",
):
    """The default impl="auto" selects Triton.

    Compute per-request SWA ring commit-inject slot locations (``swa_loc``) and
    token positions in a single fused launch, masking uncommitted lanes
    (``col >= commit_lens[row]``) to ``-1`` and matching ``torch.remainder`` for
    negative sentinel positions.

    Supports two modes:
    - Standard mode (``positions is None``): pass ``req_pool_indices``,
      ``prefix_lens``, and ``block_pos_offsets`` to compute both ``swa_loc``
      (``torch.int32``) and ``positions`` (``torch.int64``).
    - Precomputed mode (``positions is not None``): pass staged per-token
      ``positions`` and ``state_slots`` (leaving ``req_pool_indices``,
      ``prefix_lens``, and ``block_pos_offsets`` as ``None``) to compute
      ``swa_loc`` (``torch.int32``) without rewriting ``positions``.

    Args:
        commit_lens (torch.Tensor): Per-request committed token counts of shape
            ``[B]`` with dtype int32 or int64.
        stride (int): Per-request verify/commit window width (``>= 0``).
        ring_stride (int): Per-request SWA ring capacity (``> 0``).
        req_pool_indices (torch.Tensor | None): Per-request state slot indices
            of shape ``[B]`` (standard mode only).
        prefix_lens (torch.Tensor | None): Per-request prefix lengths of shape
            ``[B]`` (standard mode only).
        block_pos_offsets (torch.Tensor | None): Position offsets of shape
            ``[>= stride]`` (standard mode only).
        state_slots (torch.Tensor | None): Flattened per-token state slot
            indices of shape ``[B * stride]`` (precomputed mode only).
        positions (torch.Tensor | None): Flattened precomputed per-token
            positions of shape ``[B * stride]`` (precomputed mode only).
        impl (str): Implementation name: ``"auto"``, ``"triton"``, or
            ``"torch_native"``. Defaults to ``"auto"``.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: ``(swa_loc, positions)`` where
        ``swa_loc`` is ``torch.int32`` of shape ``[B * stride]`` and
        ``positions`` is ``torch.int64`` of shape ``[B * stride]`` in standard
        mode or the passed-in ``positions`` tensor in precomputed mode.
    """
    return get_impl_by_name("speculative.build_ring_commit_inject_layout_triton", impl)(
        commit_lens=commit_lens,
        stride=stride,
        ring_stride=ring_stride,
        req_pool_indices=req_pool_indices,
        prefix_lens=prefix_lens,
        block_pos_offsets=block_pos_offsets,
        state_slots=state_slots,
        positions=positions,
    )
