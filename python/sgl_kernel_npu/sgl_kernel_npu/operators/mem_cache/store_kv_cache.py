"""Public store KV-cache operator with TileLang (arch35) and torch_native backends."""

import os

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator
from ..utils.tilelang_utils import tilelang_arch35_api_ready

_OP = "mem_cache.store_kv_cache"
_TILELANG_UNAVAILABLE = (
    "mem_cache.store_kv_cache [impl=tilelang] requires Ascend 950 (arch35) "
    "with the TileLang-Ascend toolchain"
)

_tilelang_mod = None
_torch_native_fn = None


def _get_tilelang_mod():
    global _tilelang_mod
    if _tilelang_mod is None:
        from ...implementation.tilelang.mem_cache import store_kv_cache as mod

        _tilelang_mod = mod
    return _tilelang_mod


def _require_tilelang_mod():
    if (
        not tilelang_arch35_api_ready()
        and os.environ.get("SGL_NPU_DISABLE_TILELANG", "0") != "1"
    ):
        raise RuntimeError(_TILELANG_UNAVAILABLE)
    try:
        return _get_tilelang_mod()
    except ImportError as exc:
        raise RuntimeError(_TILELANG_UNAVAILABLE) from exc


def _tilelang_impl(
    kv,
    kv_cache,
    slot_mapping,
    *,
    layout=None,
    swa_cu_seqlens=None,
    swa_row_mapping=None,
):
    mod = _require_tilelang_mod()
    return mod.store_kv_cache(
        kv,
        kv_cache,
        slot_mapping,
        layout=layout,
        swa_cu_seqlens=swa_cu_seqlens,
        swa_row_mapping=swa_row_mapping,
    )


def _torch_native_impl(
    kv,
    kv_cache,
    slot_mapping,
    *,
    layout=None,
    swa_cu_seqlens=None,
    swa_row_mapping=None,
):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.mem_cache.store_kv_cache import (
            store_kv_cache_ref,
        )

        _torch_native_fn = store_kv_cache_ref
    return _torch_native_fn(
        kv,
        kv_cache,
        slot_mapping,
        layout=layout,
        swa_cu_seqlens=swa_cu_seqlens,
        swa_row_mapping=swa_row_mapping,
    )


@register_impl(_OP, "auto", supported_generations={Generation.ARCH35})
def _auto_arch35(
    kv,
    kv_cache,
    slot_mapping,
    *,
    layout=None,
    swa_cu_seqlens=None,
    swa_row_mapping=None,
):
    if tilelang_arch35_api_ready():
        try:
            mod = _get_tilelang_mod()
        except ImportError:
            mod = None
        if mod is not None:
            return mod.store_kv_cache(
                kv,
                kv_cache,
                slot_mapping,
                layout=layout,
                swa_cu_seqlens=swa_cu_seqlens,
                swa_row_mapping=swa_row_mapping,
            )
    return _torch_native_impl(
        kv,
        kv_cache,
        slot_mapping,
        layout=layout,
        swa_cu_seqlens=swa_cu_seqlens,
        swa_row_mapping=swa_row_mapping,
    )


@register_impl(_OP, "tilelang", supported_generations={Generation.ARCH35})
def _tilelang(
    kv,
    kv_cache,
    slot_mapping,
    *,
    layout=None,
    swa_cu_seqlens=None,
    swa_row_mapping=None,
):
    return _tilelang_impl(
        kv,
        kv_cache,
        slot_mapping,
        layout=layout,
        swa_cu_seqlens=swa_cu_seqlens,
        swa_row_mapping=swa_row_mapping,
    )


@register_impl(_OP, "auto", supported_generations={Generation.ARCH22})
def _auto_arch22(
    kv,
    kv_cache,
    slot_mapping,
    *,
    layout=None,
    swa_cu_seqlens=None,
    swa_row_mapping=None,
):
    return _torch_native_impl(
        kv,
        kv_cache,
        slot_mapping,
        layout=layout,
        swa_cu_seqlens=swa_cu_seqlens,
        swa_row_mapping=swa_row_mapping,
    )


@register_impl(_OP, "torch_native")
def _torch_native(
    kv,
    kv_cache,
    slot_mapping,
    *,
    layout=None,
    swa_cu_seqlens=None,
    swa_row_mapping=None,
):
    return _torch_native_impl(
        kv,
        kv_cache,
        slot_mapping,
        layout=layout,
        swa_cu_seqlens=swa_cu_seqlens,
        swa_row_mapping=swa_row_mapping,
    )


@register_operator(_OP)
def store_kv_cache(
    kv,
    kv_cache,
    slot_mapping,
    *,
    layout=None,
    swa_cu_seqlens=None,
    swa_row_mapping=None,
    impl="auto",
):
    """Quantize BF16 KV rows and store them into a paged KV cache.

    Args:
        kv (Tensor): BF16 source rows ``[kv_rows, ..., num_elements]`` whose
            trailing dimensions flatten to one cache token.
        kv_cache (Tensor): Writable uint8 paged cache
            ``[num_blocks, block_size, 1, bytes_per_token]``. Its token width
            infers the cache layout when ``layout`` is omitted.
        slot_mapping (Tensor): Contiguous int32 ``[n]`` destination slots;
            ``-1`` skips padding rows.
        layout (KVCacheFormat): Optional explicit cache format; inferred from
            ``kv_cache`` when omitted.
        swa_cu_seqlens (Tensor): Optional contiguous int32 ``[num_seqs + 1]``
            query boundaries for the sliding-window tail schedule.
        swa_row_mapping (Tensor): Optional contiguous int32 ``[n]`` mapping
            logical query rows to physical KV rows in CP all-gather rank order.
            Requires ``swa_cu_seqlens``.
        impl (str): ``"auto"`` (default) prefers TileLang on arch35 when its
            toolchain is ready and falls back to ``"torch_native"``; explicit
            ``"tilelang"`` or ``"torch_native"`` selects that backend.

    Returns:
        None. Writes the selected cache slots in place.
    """
    return get_impl_by_name(_OP, impl)(
        kv,
        kv_cache,
        slot_mapping,
        layout=layout,
        swa_cu_seqlens=swa_cu_seqlens,
        swa_row_mapping=swa_row_mapping,
    )
