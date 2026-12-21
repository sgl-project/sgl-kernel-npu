"""Public Inkling ShortConv cache update operator for Ascend NPU."""

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_triton_fn = None
_torch_native_fn = None


@register_impl(
    "mamba.inkling_update_sconv_cache",
    "auto",
    supported_generations={Generation.ARCH22, Generation.ARCH35},
)
@register_impl(
    "mamba.inkling_update_sconv_cache",
    "triton",
    supported_generations={Generation.ARCH22, Generation.ARCH35},
)
def _triton_impl(
    x,
    sconv_cache,
    cache_indices,
    has_initial_state,
    query_start_loc,
):
    global _triton_fn
    if _triton_fn is None:
        from ...implementation.triton.mamba.inkling_sconv import (
            update_sconv_cache,
        )

        _triton_fn = update_sconv_cache
    return _triton_fn(x, sconv_cache, cache_indices, has_initial_state, query_start_loc)


@register_impl(
    "mamba.inkling_update_sconv_cache",
    "torch_native",
    supported_generations={Generation.ARCH22, Generation.ARCH35},
)
def _torch_native_impl(
    x,
    sconv_cache,
    cache_indices,
    has_initial_state,
    query_start_loc,
):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.triton.mamba.inkling_sconv import (
            update_sconv_cache_torch,
        )

        _torch_native_fn = update_sconv_cache_torch
    return _torch_native_fn(
        x, sconv_cache, cache_indices, has_initial_state, query_start_loc
    )


@register_operator("mamba.inkling_update_sconv_cache")
def inkling_update_sconv_cache(
    x,
    sconv_cache,
    cache_indices,
    has_initial_state,
    query_start_loc,
    *,
    impl="auto",
):
    """Update Inkling ShortConv rolling cache ``[max_slots, W-1, D]`` in place."""
    return get_impl_by_name("mamba.inkling_update_sconv_cache", impl)(
        x, sconv_cache, cache_indices, has_initial_state, query_start_loc
    )
