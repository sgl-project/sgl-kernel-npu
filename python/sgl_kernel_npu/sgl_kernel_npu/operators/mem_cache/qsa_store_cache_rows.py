from ..utils.registry import get_impl_by_name, register_impl, register_operator

OP = "mem_cache.qsa_store_cache_rows"

_triton_fn = None
_torch_native_fn = None


@register_impl(OP, "auto")
@register_impl(OP, "triton")
def _triton_impl(cache, slot_mapping, rows):
    global _triton_fn
    if _triton_fn is None:
        from ...implementation.triton.mem_cache.qsa_store_cache_rows import (
            qsa_store_cache_rows,
        )

        _triton_fn = qsa_store_cache_rows
    return _triton_fn(cache, slot_mapping, rows)


@register_impl(OP, "torch_native")
def _torch_native_impl(cache, slot_mapping, rows):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.mem_cache.qsa_store_cache_rows import (
            qsa_store_cache_rows,
        )

        _torch_native_fn = qsa_store_cache_rows
    return _torch_native_fn(cache, slot_mapping, rows)


@register_operator(OP)
def qsa_store_cache_rows(cache, slot_mapping, rows, *, impl="auto"):
    """Write rows to cache slots in place, skipping IDs outside [0,P*S).

    cache (Tensor): Writable [P,S,1,D] cache with P pages of S slots each.
        Triton supports D <= 128.
    slot_mapping (Tensor): int32/int64 slot IDs of any shape, flattened in
        row order. Slot 0 is valid. Only dummy slots may receive repeated writes.
    rows (Tensor): [N,D] or [N,1,D] with the cache dtype, e.g. BF16 keys or
        int64 positions. Pair rows and slot IDs up to the shorter length.
    impl (str): "auto" (default) selects "triton". "torch_native" runs the reference.
    """
    return get_impl_by_name(OP, impl)(cache, slot_mapping, rows)
