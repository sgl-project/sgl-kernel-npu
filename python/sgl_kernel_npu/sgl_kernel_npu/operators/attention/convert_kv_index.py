"""Public convert KV index operator with TileLang (arch35) and torch_native backends."""

import os

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator
from ..utils.tilelang_utils import tilelang_arch35_api_ready

_OP = "attention.convert_kv_index"
_TILELANG_UNAVAILABLE = (
    "attention.convert_kv_index [impl=tilelang] requires Ascend 950 (arch35) "
    "with the TileLang-Ascend toolchain"
)

_tilelang_mod = None
_torch_native_fn = None


def _get_tilelang_mod():
    global _tilelang_mod
    if _tilelang_mod is None:
        from ...implementation.tilelang.attention import convert_kv_index as mod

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


def _tilelang_impl(topk_idxs, block_size, context_lens, block_tables):
    mod = _require_tilelang_mod()
    return mod.convert_kv_index(topk_idxs, block_size, context_lens, block_tables)


def _torch_native_impl(topk_idxs, block_size, context_lens, block_tables):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.attention.convert_kv_index import (
            convert_kv_index_ref,
        )

        _torch_native_fn = convert_kv_index_ref
    topk_idxs.copy_(_torch_native_fn(topk_idxs, block_size, context_lens, block_tables))


@register_impl(_OP, "auto", supported_generations={Generation.ARCH35})
def _auto_arch35(topk_idxs, block_size, context_lens, block_tables):
    if tilelang_arch35_api_ready():
        try:
            mod = _get_tilelang_mod()
        except ImportError:
            mod = None
        if mod is not None:
            return mod.convert_kv_index(
                topk_idxs, block_size, context_lens, block_tables
            )
    return _torch_native_impl(topk_idxs, block_size, context_lens, block_tables)


@register_impl(_OP, "tilelang", supported_generations={Generation.ARCH35})
def _tilelang(topk_idxs, block_size, context_lens, block_tables):
    return _tilelang_impl(topk_idxs, block_size, context_lens, block_tables)


@register_impl(_OP, "auto", supported_generations={Generation.ARCH22})
def _auto_arch22(topk_idxs, block_size, context_lens, block_tables):
    return _torch_native_impl(topk_idxs, block_size, context_lens, block_tables)


@register_impl(_OP, "torch_native")
def _torch_native(topk_idxs, block_size, context_lens, block_tables):
    return _torch_native_impl(topk_idxs, block_size, context_lens, block_tables)


@register_operator(_OP)
def convert_kv_index(
    topk_idxs,
    block_size,
    context_lens,
    block_tables,
    *,
    impl="auto",
):
    """Map logical top-k token indices to physical KV-cache slots in place.

    Args:
        topk_idxs (Tensor): Contiguous int32
            ``[bsz, seqlen_q, topk_tokens]`` remapped in place; positions at or
            beyond ``context_lens[b, s]`` are set to ``-1``.
        block_size (int): Positive page size.
        context_lens (Tensor): Contiguous int32 ``[bsz, seqlen_q]`` valid
            lengths.
        block_tables (Tensor): Contiguous int32 ``[bsz, max_num_blocks]``
            logical-to-physical page tables.
        impl (str): ``"auto"`` (default) prefers TileLang on arch35 when its
            toolchain is ready and falls back to ``"torch_native"``; explicit
            ``"tilelang"`` or ``"torch_native"`` selects that backend.

    Returns:
        None. Updates ``topk_idxs`` in place.
    """
    return get_impl_by_name(_OP, impl)(
        topk_idxs, block_size, context_lens, block_tables
    )
