"""Registered MegaMoE interface backed by cann_ops_transformer or vendored arch22 AscendC."""

import inspect
import os
from typing import Any, Dict

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator
from .mega_moe_arch22 import check_arch22_ascendc_supported, mega_moe_arch22

_mega_moe_fn = None
_get_symm_buffer_fn = None


def _load_backend():
    global _mega_moe_fn, _get_symm_buffer_fn
    if _mega_moe_fn is None or _get_symm_buffer_fn is None:
        from cann_ops_transformer.ops import get_symm_buffer_for_mega_moe, mega_moe

        _mega_moe_fn = mega_moe
        _get_symm_buffer_fn = get_symm_buffer_for_mega_moe
    return _mega_moe_fn, _get_symm_buffer_fn


_ARCH22_ONLY = frozenset({Generation.ARCH22})
_SUPPORTED_GENERATIONS = frozenset({Generation.ARCH22, Generation.ARCH35})

_ARCH22_KEYWORDS = frozenset(inspect.signature(mega_moe_arch22).parameters)


@register_impl("moe.mega_moe", "auto", supported_generations=_SUPPORTED_GENERATIONS)
def _auto_impl(*args: Any, **kwargs: Any):
    if _auto_prefers_ascendc(kwargs) and _ARCH22_KEYWORDS.issuperset(kwargs):
        return mega_moe_arch22(*args, **kwargs)
    mega_moe_fn, _ = _load_backend()
    return mega_moe_fn(*args, **kwargs)


def _auto_prefers_ascendc(kwargs: Dict[str, Any]) -> bool:
    choice = os.environ.get("SGL_MEGA_MOE_ARCH22_IMPL", "ascendc").strip().lower()
    if choice in ("cann_ops_transformer", "provider", "off", "0"):
        return False
    if choice not in ("ascendc", "auto", "1"):
        raise ValueError(
            "SGL_MEGA_MOE_ARCH22_IMPL must be 'ascendc' or 'cann_ops_transformer', "
            f"got {choice!r}"
        )
    reason = check_arch22_ascendc_supported(
        activation=kwargs.get("activation", "swiglu"),
        scales=kwargs.get("scales"),
        weight1_type=kwargs.get("weight1_type"),
        weight2_type=kwargs.get("weight2_type"),
        shared_expert_quant_out_dtype=kwargs.get("shared_expert_quant_out_dtype"),
        shared_weight1_type=kwargs.get("shared_weight1_type"),
        shared_weight2_type=kwargs.get("shared_weight2_type"),
        shared_l1_weights=kwargs.get("shared_l1_weights"),
    )
    return reason is None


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

    On ARCH22 (Atlas A2/A3), auto selects the vendored upstream AscendC
    implementation (ops-transformer@026e530ae, SglMegaMoe) when supported, and
    falls back to cann_ops_transformer otherwise. Set
    SGL_MEGA_MOE_ARCH22_IMPL=cann_ops_transformer to force the toolkit provider.
    On ARCH35, auto selects cann_ops_transformer.

    Accepted keyword arguments on the arch22 ascendc path: x, topk_ids,
    topk_weights, l1_weights, l2_weights, sym_buffer, l1_weights_sf,
    l2_weights_sf, l1_bias, l2_bias, x_active_mask, scales, activation,
    activation_clamp, activation_params, weight1_type, weight2_type,
    shared_expert_quant_out_dtype, shared_weight1_type, shared_weight2_type,
    shared_l1_weights, shared_l2_weights, shared_l1_weights_sf,
    shared_l2_weights_sf, shared_l1_bias and shared_l2_bias. Calls carrying
    other keyword arguments are forwarded to cann_ops_transformer unchanged.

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

    auto selects cann_ops_transformer (shared Mc2MoeContext ABI used by both
    the provider MegaMoe and the vendored SglMegaMoe).
    """

    return get_impl_by_name("moe.get_symm_buffer_for_mega_moe", impl)(*args, **kwargs)
