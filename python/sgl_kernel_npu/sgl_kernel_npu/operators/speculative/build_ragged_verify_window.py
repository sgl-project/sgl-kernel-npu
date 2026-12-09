"""Public build_ragged_verify_window_triton operator and backend registration."""

from ..utils.registry import get_impl_by_name, register_impl, register_operator

_triton_fn = None
_torch_native_fn = None


@register_impl("speculative.build_ragged_verify_window_triton", "auto")
@register_impl("speculative.build_ragged_verify_window_triton", "triton")
def _triton_impl(**kwargs):
    global _triton_fn
    if _triton_fn is None:
        from ...implementation.triton.speculative.build_ragged_verify_window import (
            build_ragged_verify_window_triton,
        )

        _triton_fn = build_ragged_verify_window_triton
    return _triton_fn(**kwargs)


@register_impl("speculative.build_ragged_verify_window_triton", "torch_native")
def _torch_native_impl(**kwargs):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.speculative.build_ragged_verify_window import (
            build_ragged_verify_window_triton,
        )

        _torch_native_fn = build_ragged_verify_window_triton
    return _torch_native_fn(**kwargs)


@register_operator("speculative.build_ragged_verify_window_triton")
def build_ragged_verify_window_triton(
    *,
    verify_lens,
    prefix_lens,
    req_pool_indices,
    req_to_token,
    draft_block_ids,
    draft_tokens,
    padded_total,
    verify_num_draft_tokens,
    impl="auto",
):
    """The default impl="auto" selects Triton.

    Pack ragged per-request DSpark target-verify windows into four flat int64
    buffers of length ``padded_total`` (positions, verify_cache_loc,
    verify_ids, and window_index), zero-filling tail lanes beyond
    ``sum(verify_lens)`` except ``window_index``, which uses ``-1``.

    Args:
        verify_lens (torch.Tensor): Per-request verify token counts of shape
            ``[B]`` with dtype int32 or int64.
        prefix_lens (torch.Tensor): Per-request committed prefix lengths of
            shape ``[B]`` with dtype int32 or int64 on the same device.
        req_pool_indices (torch.Tensor): Request pool row indices into
            ``req_to_token`` of shape ``[B]`` with dtype int32 or int64.
        req_to_token (torch.Tensor): Request-to-KV-slot table of shape
            ``[M, S]`` with dtype int32 or int64 and unit inner stride.
        draft_block_ids (torch.Tensor): Anchor token IDs in column 0 of shape
            ``[B, >= 1]`` with dtype int32 or int64.
        draft_tokens (torch.Tensor): Draft token IDs of shape ``[B, W - 1]``
            with dtype int32 or int64 and unit inner stride when columns > 0.
        padded_total (int): Padded flat output length (``>= 0``).
        verify_num_draft_tokens (int): Full per-request verify width ``W``
            (``>= 1``).
        impl (str): Implementation name: ``"auto"``, ``"triton"``, or
            ``"torch_native"``. Defaults to ``"auto"``.

    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ``(positions, verify_cache_loc, verify_ids, window_index)``, each a
        ``torch.int64`` tensor of shape ``[padded_total]``.
    """
    return get_impl_by_name("speculative.build_ragged_verify_window_triton", impl)(
        verify_lens=verify_lens,
        prefix_lens=prefix_lens,
        req_pool_indices=req_pool_indices,
        req_to_token=req_to_token,
        draft_block_ids=draft_block_ids,
        draft_tokens=draft_tokens,
        padded_total=padded_total,
        verify_num_draft_tokens=verify_num_draft_tokens,
    )
