"""Public load paged KV-cache operator with TileLang (arch35) and torch_native backends."""

import os

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator
from ..utils.tilelang_utils import tilelang_arch35_api_ready

_OP = "mem_cache.load_paged_kv_cache"
_TILELANG_UNAVAILABLE = (
    "mem_cache.load_paged_kv_cache [impl=tilelang] requires Ascend 950 (arch35) "
    "with the TileLang-Ascend toolchain"
)

_tilelang_mod = None
_torch_native_fn = None


def _get_tilelang_mod():
    global _tilelang_mod
    if _tilelang_mod is None:
        from ...implementation.tilelang.mem_cache import load_paged_kv_cache as mod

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
    kv_cache,
    load_segments,
    total_k,
    out=None,
    *,
    layout=None,
    sf_format=None,
):
    mod = _require_tilelang_mod()
    return mod.load_paged_kv_cache(
        kv_cache,
        load_segments,
        total_k,
        out,
        layout=layout,
        sf_format=sf_format,
    )


def _torch_native_impl(
    kv_cache,
    load_segments,
    total_k,
    out=None,
    *,
    layout=None,
    sf_format=None,
):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.mem_cache.load_paged_kv_cache import (
            load_paged_kv_cache_ref,
        )

        _torch_native_fn = load_paged_kv_cache_ref
    return _torch_native_fn(
        kv_cache,
        load_segments,
        total_k,
        out,
        layout=layout,
        sf_format=sf_format,
    )


@register_impl(_OP, "auto", supported_generations={Generation.ARCH35})
def _auto_arch35(
    kv_cache,
    load_segments,
    total_k,
    out=None,
    *,
    layout=None,
    sf_format=None,
):
    if tilelang_arch35_api_ready():
        try:
            mod = _get_tilelang_mod()
        except ImportError:
            mod = None
        if mod is not None:
            return mod.load_paged_kv_cache(
                kv_cache,
                load_segments,
                total_k,
                out,
                layout=layout,
                sf_format=sf_format,
            )
    return _torch_native_impl(
        kv_cache,
        load_segments,
        total_k,
        out,
        layout=layout,
        sf_format=sf_format,
    )


@register_impl(_OP, "tilelang", supported_generations={Generation.ARCH35})
def _tilelang(
    kv_cache,
    load_segments,
    total_k,
    out=None,
    *,
    layout=None,
    sf_format=None,
):
    return _tilelang_impl(
        kv_cache,
        load_segments,
        total_k,
        out,
        layout=layout,
        sf_format=sf_format,
    )


@register_impl(_OP, "auto", supported_generations={Generation.ARCH22})
def _auto_arch22(
    kv_cache,
    load_segments,
    total_k,
    out=None,
    *,
    layout=None,
    sf_format=None,
):
    return _torch_native_impl(
        kv_cache,
        load_segments,
        total_k,
        out,
        layout=layout,
        sf_format=sf_format,
    )


@register_impl(_OP, "torch_native")
def _torch_native(
    kv_cache,
    load_segments,
    total_k,
    out=None,
    *,
    layout=None,
    sf_format=None,
):
    return _torch_native_impl(
        kv_cache,
        load_segments,
        total_k,
        out,
        layout=layout,
        sf_format=sf_format,
    )


@register_operator(_OP)
def load_paged_kv_cache(
    kv_cache,
    load_segments,
    total_k,
    out=None,
    *,
    layout=None,
    sf_format=None,
    impl="auto",
):
    """Load compact physical-block ranges from a paged KV cache.

    Args:
        kv_cache (Tensor): Uint8 paged cache
            ``[num_blocks, block_size, 1, bytes_per_token]``. Its token width
            infers the cache layout when ``layout`` is omitted.
        load_segments (Tensor): Contiguous int32 ``[num_segments, 4]`` rows of
            ``[src_block_id, src_begin, src_end, dst_offset]``. ``src_block_id
            == -1`` writes zeros; output ranges must not overlap.
        total_k (int): Number of logical output tokens.
        out (Tensor): Optional contiguous BF16
            ``[total_k, num_elements]`` destination for layouts that
            dequantize to BF16.
        layout (KVCacheFormat): Optional explicit cache format; inferred from
            ``kv_cache`` when omitted.
        sf_format (str): Optional ``"ue8m0"`` or ``"e4m3"`` used only to
            disambiguate the inferred layout.
        impl (str): ``"auto"`` (default) prefers TileLang on arch35 when its
            toolchain is ready and falls back to ``"torch_native"``; explicit
            ``"tilelang"`` or ``"torch_native"`` selects that backend.

    Returns:
        KVCacheTensors. Main/SWA layouts populate ``bf16_data``; index layouts
        return quantized values and scales.
    """
    return get_impl_by_name(_OP, impl)(
        kv_cache,
        load_segments,
        total_k,
        out,
        layout=layout,
        sf_format=sf_format,
    )
