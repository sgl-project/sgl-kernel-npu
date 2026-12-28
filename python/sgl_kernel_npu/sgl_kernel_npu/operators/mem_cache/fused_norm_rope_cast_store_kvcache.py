"""Public fused norm/RoPE/cast/store operator with TileLang (arch35) and torch_native backends."""

import os

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator
from ..utils.tilelang_utils import tilelang_arch35_api_ready

_OP = "mem_cache.fused_norm_rope_cast_store_kvcache"
_TILELANG_UNAVAILABLE = (
    "mem_cache.fused_norm_rope_cast_store_kvcache [impl=tilelang] requires "
    "Ascend 950 (arch35) with the TileLang-Ascend toolchain"
)

_tilelang_mod = None
_torch_native_fn = None


def _get_tilelang_mod():
    global _tilelang_mod
    if _tilelang_mod is None:
        from ...implementation.tilelang.mem_cache import (
            fused_norm_rope_cast_store_kvcache as mod,
        )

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


def _tilelang_impl(x, norm_args=None, rope_args=None, cast_args=None, out_args=None):
    mod = _require_tilelang_mod()
    return mod.fused_norm_rope_cast_store_kvcache(
        x, norm_args, rope_args, cast_args, out_args
    )


def _torch_native_impl(
    x, norm_args=None, rope_args=None, cast_args=None, out_args=None
):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.mem_cache.fused_norm_rope_cast_store_kvcache import (
            fused_norm_rope_cast_store_kvcache_ref,
        )

        _torch_native_fn = fused_norm_rope_cast_store_kvcache_ref
    return _torch_native_fn(x, norm_args, rope_args, cast_args, out_args)


@register_impl(_OP, "auto", supported_generations={Generation.ARCH35})
def _auto_arch35(x, norm_args=None, rope_args=None, cast_args=None, out_args=None):
    if tilelang_arch35_api_ready():
        try:
            mod = _get_tilelang_mod()
        except ImportError:
            mod = None
        if mod is not None:
            return mod.fused_norm_rope_cast_store_kvcache(
                x, norm_args, rope_args, cast_args, out_args
            )
    return _torch_native_impl(x, norm_args, rope_args, cast_args, out_args)


@register_impl(_OP, "tilelang", supported_generations={Generation.ARCH35})
def _tilelang(x, norm_args=None, rope_args=None, cast_args=None, out_args=None):
    return _tilelang_impl(x, norm_args, rope_args, cast_args, out_args)


@register_impl(_OP, "auto", supported_generations={Generation.ARCH22})
def _auto_arch22(x, norm_args=None, rope_args=None, cast_args=None, out_args=None):
    return _torch_native_impl(x, norm_args, rope_args, cast_args, out_args)


@register_impl(_OP, "torch_native")
def _torch_native(x, norm_args=None, rope_args=None, cast_args=None, out_args=None):
    return _torch_native_impl(x, norm_args, rope_args, cast_args, out_args)


@register_operator(_OP)
def fused_norm_rope_cast_store_kvcache(
    x,
    norm_args=None,
    rope_args=None,
    cast_args=None,
    out_args=None,
    *,
    impl="auto",
):
    """Optionally fuse attention-row transforms and their final KV-cache store.

    Args:
        x (Tensor): BF16 ``[num_tokens, num_heads, head_dim]`` or
            ``[num_tokens, head_dim]`` rows with a contiguous last dimension
            and head/token strides that are multiples of 16.
        norm_args (NormArgs): Optional RMSNorm ``weight`` ``[head_dim]`` BF16
            and ``eps``.
        rope_args (RopeArgs): Optional ``positions`` ``[num_tokens]`` and
            ``cos_sin_cache`` ``[max_position, rotary_dim]`` FP32.
        cast_args (CastArgs): Optional FP8/FP4 per-channel cast settings.
        out_args (Tensor | ContiguousOutArgs | KVCacheOutArgs): Optional
            caller-owned output or paged-cache store description.
        impl (str): ``"auto"`` (default) prefers TileLang on arch35 when its
            toolchain is ready and falls back to ``"torch_native"``; explicit
            ``"tilelang"`` or ``"torch_native"`` selects that backend.

    Returns:
        BF16 tensor, ``(quantized, sf)`` pair, or None for cache-only output.
    """
    return get_impl_by_name(_OP, impl)(x, norm_args, rope_args, cast_args, out_args)
