"""Public operators for the QSA/PLE/HC model contracts."""

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator
from ..utils.tilelang_utils import tilelang_available

_qsa_sparse_attention_tilelang_mod = None
_qsa_sparse_attention_triton_fn = None
_qsa_sparse_attention_torch_fn = None
SUPPORTS_GENERAL_SHAPES = True


def _get_tilelang_mod():
    global _qsa_sparse_attention_tilelang_mod
    if _qsa_sparse_attention_tilelang_mod is None:
        from ...implementation.tilelang.attention import (
            qsa_sparse_attention as mod,
        )

        _qsa_sparse_attention_tilelang_mod = mod
    return _qsa_sparse_attention_tilelang_mod


@register_impl(
    "attention.qsa_sparse_attention",
    "auto",
    supported_generations={Generation.ARCH35},
)
def _qsa_sparse_attention_auto_arch35(q, k, v, slots, softmax_scale=None):
    if tilelang_available():
        mod = _get_tilelang_mod()
        if mod.can_run_sparse_attention(q, k, v, slots):
            return mod.sparse_attention(q, k, v, slots, softmax_scale)
    return _qsa_sparse_attention_triton(q, k, v, slots, softmax_scale)


@register_impl(
    "attention.qsa_sparse_attention",
    "tilelang",
    supported_generations={Generation.ARCH35},
)
def _qsa_sparse_attention_tilelang(q, k, v, slots, softmax_scale=None):
    return _get_tilelang_mod().sparse_attention(q, k, v, slots, softmax_scale)


@register_impl(
    "attention.qsa_sparse_attention",
    "auto",
    supported_generations={Generation.ARCH22},
)
@register_impl(
    "attention.qsa_sparse_attention",
    "triton",
    supported_generations={Generation.ARCH22, Generation.ARCH35},
)
def _qsa_sparse_attention_triton(q, k, v, slots, softmax_scale=None):
    global _qsa_sparse_attention_triton_fn
    if _qsa_sparse_attention_triton_fn is None:
        from ...implementation.triton.attention.qsa_sparse_attention import (
            sparse_attention,
        )

        _qsa_sparse_attention_triton_fn = sparse_attention
    return _qsa_sparse_attention_triton_fn(q, k, v, slots, softmax_scale)


@register_impl(
    "attention.qsa_sparse_attention",
    "torch_native",
    supported_generations={Generation.ARCH22, Generation.ARCH35},
)
def _qsa_sparse_attention_torch(q, k, v, slots, softmax_scale=None):
    global _qsa_sparse_attention_torch_fn
    if _qsa_sparse_attention_torch_fn is None:
        from ...implementation.torch_native.attention.qsa_sparse_attention import (
            sparse_attention,
        )

        _qsa_sparse_attention_torch_fn = sparse_attention
    return _qsa_sparse_attention_torch_fn(q, k, v, slots, softmax_scale)


@register_operator("attention.qsa_sparse_attention")
def qsa_sparse_attention(q, k, v, slots, softmax_scale=None, *, impl="auto"):
    """Compute sparse grouped-query attention over physical slot indices.

    q is BF16 [R, Hq, D]; k and v are contiguous BF16 [N, Hkv, D] on the same
    NPU, with Hq divisible by Hkv and 1 <= D <= 512. slots is int32 [R, S];
    negative entries are padding. q/slots may have row gaps; k/v must be
    contiguous. softmax_scale is a float or None; None and zero select D**-0.5.
    Return contiguous BF16 shaped as q, with zero empty rows. impl defaults to
    auto, preferring TileLang on arch35 when alignment/GQA constraints are
    satisfied and falling back to the Triton implementation.

    torch_native is an independent accuracy reference for use outside graph
    capture; it is never selected automatically after a failure.
    """
    return get_impl_by_name("attention.qsa_sparse_attention", impl)(
        q, k, v, slots, softmax_scale
    )


qsa_sparse_attention.SUPPORTS_GENERAL_SHAPES = True
