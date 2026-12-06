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
    """Dispatch to the selected build_ragged_verify_window_triton implementation."""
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
