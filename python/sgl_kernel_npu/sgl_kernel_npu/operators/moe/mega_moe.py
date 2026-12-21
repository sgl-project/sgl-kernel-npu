"""Registered MegaMoE interface backed by the bundled cann_ops_transformer provider."""

from typing import Any

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator
from .mega_moe_arch22 import mega_moe_arch22

_mega_moe_fn = None
_get_symm_buffer_fn = None


def _load_backend():
    global _mega_moe_fn, _get_symm_buffer_fn
    if _mega_moe_fn is None or _get_symm_buffer_fn is None:
        try:
            from ..._third_party.sgl_ops_transformer_megamoe.ops import (
                get_symm_buffer_for_mega_moe,
                mega_moe,
            )
        except ModuleNotFoundError as error:
            if not (error.name or "").startswith("sgl_kernel_npu._third_party"):
                raise
            from cann_ops_transformer.ops import (
                get_symm_buffer_for_mega_moe,
                mega_moe,
            )

        _mega_moe_fn = mega_moe
        _get_symm_buffer_fn = get_symm_buffer_for_mega_moe
    return _mega_moe_fn, _get_symm_buffer_fn


_ARCH22_ONLY = frozenset({Generation.ARCH22})
_SUPPORTED_GENERATIONS = frozenset({Generation.ARCH22, Generation.ARCH35})


@register_impl("moe.mega_moe", "auto", supported_generations=_SUPPORTED_GENERATIONS)
@register_impl(
    "moe.mega_moe", "cann_ops_transformer", supported_generations=_SUPPORTED_GENERATIONS
)
def _cann_ops_transformer_impl(*args: Any, **kwargs: Any):
    mega_moe_fn, _ = _load_backend()
    return mega_moe_fn(*args, **kwargs)


@register_impl("moe.mega_moe", "ascendc", supported_generations=_ARCH22_ONLY)
def _ascendc_impl(*args: Any, **kwargs: Any):
    return mega_moe_arch22(*args, **kwargs)


@register_operator("moe.mega_moe")
def mega_moe(*args: Any, impl: str = "auto", **kwargs: Any):
    """Dispatch tokens, run expert FFNs, and combine.

    On ARCH22 and ARCH35, auto selects cann_ops_transformer (the bundled
    ops-transformer@e833181ce MegaMoE provider when present, otherwise the
    installed cann_ops_transformer provider). impl="ascendc" remains available
    on ARCH22 for the vendored SglMegaMoe implementation.

    Forward provider arguments unchanged: x [T,H], topk_ids/topk_weights [T,K],
    per-expert l1_weights/l2_weights and a live sym_buffer. Return
    (output [T,H], local expert token counts).
    """

    return get_impl_by_name("moe.mega_moe", impl)(*args, **kwargs)


@register_impl(
    "moe.get_symm_buffer_for_mega_moe",
    "auto",
    supported_generations=_SUPPORTED_GENERATIONS,
)
@register_impl(
    "moe.get_symm_buffer_for_mega_moe",
    "cann_ops_transformer",
    supported_generations=_SUPPORTED_GENERATIONS,
)
def _cann_ops_transformer_buffer_impl(*args: Any, **kwargs: Any):
    _, get_buffer = _load_backend()
    return get_buffer(*args, **kwargs)


@register_operator("moe.get_symm_buffer_for_mega_moe")
def get_symm_buffer_for_mega_moe(*args: Any, impl: str = "auto", **kwargs: Any):
    """Create an EP communication buffer.

    auto selects cann_ops_transformer (the bundled ops-transformer@e833181ce
    provider when present, otherwise the installed provider; shared
    Mc2MoeContext ABI used by both the provider MegaMoe and the vendored
    SglMegaMoe).
    """

    return get_impl_by_name("moe.get_symm_buffer_for_mega_moe", impl)(*args, **kwargs)
