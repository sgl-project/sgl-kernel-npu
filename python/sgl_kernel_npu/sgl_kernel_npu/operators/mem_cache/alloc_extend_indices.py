"""Public alloc extend indices."""

from ..utils.registry import get_impl_by_name, register_impl, register_operator

_triton_fn = None
_triton_small_page_fn = None
_torch_native_fn = None


@register_impl("mem_cache.alloc_extend_indices", "triton")
def _triton_impl(
    pre_lens,
    seq_lens,
    last_loc,
    free_pages,
    page_size,
    out_indices,
    max_num_extend_tokens,
):
    global _triton_fn
    if _triton_fn is None:
        from ...implementation.triton.mem_cache.alloc_extend_indices import (
            alloc_extend_indices,
        )

        _triton_fn = alloc_extend_indices
    return _triton_fn(
        pre_lens,
        seq_lens,
        last_loc,
        free_pages,
        page_size,
        out_indices,
        max_num_extend_tokens,
    )


@register_impl("mem_cache.alloc_extend_indices", "triton_small_page")
def _triton_small_page_impl(
    pre_lens,
    seq_lens,
    last_loc,
    free_pages,
    page_size,
    out_indices,
    max_num_extend_tokens,
):
    global _triton_small_page_fn
    if _triton_small_page_fn is None:
        from ...implementation.triton.mem_cache.alloc_extend_indices_small_page import (
            alloc_extend_indices,
        )

        _triton_small_page_fn = alloc_extend_indices
    return _triton_small_page_fn(
        pre_lens, seq_lens, last_loc, free_pages, page_size, out_indices
    )


@register_impl("mem_cache.alloc_extend_indices", "torch_native")
def _torch_native_impl(
    pre_lens,
    seq_lens,
    last_loc,
    free_pages,
    page_size,
    out_indices,
    max_num_extend_tokens,
):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.mem_cache.alloc_extend_indices import (
            alloc_extend_indices,
        )

        _torch_native_fn = alloc_extend_indices
    return _torch_native_fn(
        pre_lens,
        seq_lens,
        last_loc,
        free_pages,
        page_size,
        out_indices,
        max_num_extend_tokens,
    )


@register_impl("mem_cache.alloc_extend_indices", "auto")
def _auto_impl(*args, num_new_pages=None):
    if num_new_pages is not None and num_new_pages < 200:
        return _triton_small_page_impl(*args)
    return _triton_impl(*args)


@register_operator("mem_cache.alloc_extend_indices")
def alloc_extend_indices(
    pre_lens,
    seq_lens,
    last_loc,
    free_pages,
    page_size,
    out_indices,
    max_num_extend_tokens,
    *,
    impl="auto",
    num_new_pages=None,
):
    """Fills packed slot indices for appended tokens, first using the old partial page and then consuming free page IDs in batch order. This interface returns no page-count buffer and does not mutate free_pages. It preserves the index dtypes of the caller-provided tensors.

    Args:
        pre_lens (Tensor): Contiguous INT32/INT64 [batch] existing sequence lengths. Default: Required.
        seq_lens (Tensor): Contiguous INT32/INT64 [batch] target lengths, at least pre_lens. Default: Required.
        last_loc (Tensor): Contiguous integer [batch] last occupied slot; -1 for empty prefixes. Default: Required.
        free_pages (Tensor): Contiguous integer [pages] free page IDs, sufficient for all extensions. Default: Required.
        page_size (int): Number of slots per page, greater than zero. Default: Required.
        out_indices (Tensor): Writable integer [sum(seq_lens-pre_lens)] packed slots. Default: Required.
        max_num_extend_tokens (int): Upper bound on each request's appended token count. triton_small_page reads the actual counts from the length tensors. Default: Required.
        impl (str): Selects auto, triton, triton_small_page, or torch_native. Default: 'auto'.
        num_new_pages (int or None): Total new KV pages required by the batch, computed by the caller. auto uses triton_small_page below 200 new pages and triton otherwise. Default: None.

    Returns:
        Writes out_indices in place.
    """
    args = (
        pre_lens,
        seq_lens,
        last_loc,
        free_pages,
        page_size,
        out_indices,
        max_num_extend_tokens,
    )
    if impl == "auto":
        return _auto_impl(*args, num_new_pages=num_new_pages)
    impl_fn = get_impl_by_name("mem_cache.alloc_extend_indices", impl)
    return impl_fn(*args)
