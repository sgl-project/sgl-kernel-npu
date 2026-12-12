"""Registered MegaMoE interface backed by cann_ops_transformer MC2."""

from typing import Any

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_mega_moe_fn = None
_get_symm_buffer_fn = None


def _load_backend():
    global _mega_moe_fn, _get_symm_buffer_fn
    if _mega_moe_fn is None or _get_symm_buffer_fn is None:
        from cann_ops_transformer.ops import get_symm_buffer_for_mega_moe, mega_moe

        _mega_moe_fn = mega_moe
        _get_symm_buffer_fn = get_symm_buffer_for_mega_moe
    return _mega_moe_fn, _get_symm_buffer_fn


# Only ARCH22 and ARCH35 are supported; do not opt future architectures in.
_SUPPORTED_GENERATIONS = frozenset({Generation.ARCH22, Generation.ARCH35})
_ARCH22 = frozenset({Generation.ARCH22})

# ``SGL_MEGA_MOE_A3_NATIVE=auto`` makes ``impl="auto"`` the native A3 kernel
# (``torch.ops.npu.mega_moe_a3``) on arch22, with provider fallback. The default
# keeps the provider for both generations. ``impl="ascendc_a3"`` selects the
# native kernel explicitly, independently of that variable.
try:
    from ...implementation.ascendc_a3.mega_moe_a3 import (
        MegaMoeA3NotSupported,
        native_mode,
    )

    _NATIVE_MODULE = True
    _NATIVE_AUTO = native_mode() == "auto"
except ImportError:  # pragma: no cover - the implementation package is optional
    MegaMoeA3NotSupported = None
    _NATIVE_MODULE = False
    _NATIVE_AUTO = False
_AUTO_GENERATIONS = (
    _SUPPORTED_GENERATIONS - _ARCH22 if _NATIVE_AUTO else _SUPPORTED_GENERATIONS
)


@register_impl("moe.mega_moe", "auto", supported_generations=_AUTO_GENERATIONS)
@register_impl(
    "moe.mega_moe", "cann_ops_transformer", supported_generations=_SUPPORTED_GENERATIONS
)
def _cann_ops_transformer_impl(*args: Any, **kwargs: Any):
    mega_moe_fn, _ = _load_backend()
    return mega_moe_fn(*args, **kwargs)


def _ascendc_a3_impl(*args: Any, **kwargs: Any):
    """Native A3 kernel first; unsupported calls go to the provider unchanged."""

    import warnings

    from ...implementation.ascendc_a3.mega_moe_a3 import run

    try:
        return run(*args, **kwargs)
    except MegaMoeA3NotSupported as error:
        reason = str(error)
    # A host-side rejection of the native op itself is not turned into a fallback:
    # the ranks already agreed on the kernel, and switching one rank would leave
    # the others waiting inside the collective.
    warnings.warn(
        f"mega_moe: falling back to cann_ops_transformer ({reason})", stacklevel=2
    )
    mega_moe_fn, _ = _load_backend()
    return mega_moe_fn(*args, **kwargs)


# ``ascendc_a3`` is addressable on arch22 whether or not the environment switched
# ``auto`` to it, so tests and callers select the kernel with ``impl="ascendc_a3"``
# instead of depending on import-time environment order. It only exists when the
# wheel carries the native module.
if _NATIVE_MODULE:
    _ascendc_a3_impl = register_impl(
        "moe.mega_moe", "ascendc_a3", supported_generations=_ARCH22
    )(_ascendc_a3_impl)
    if _NATIVE_AUTO:
        _ascendc_a3_impl = register_impl(
            "moe.mega_moe", "auto", supported_generations=_ARCH22
        )(_ascendc_a3_impl)


@register_operator("moe.mega_moe")
def mega_moe(*args: Any, impl: str = "auto", **kwargs: Any):
    """Dispatch tokens, run expert FFNs, and combine.

    auto selects cann_ops_transformer (CANN 9.2), or the native A3 kernel on
    arch22 when SGL_MEGA_MOE_A3_NATIVE=auto is set at import time.
    ascendc_a3 (arch22 only) selects the native kernel explicitly; the same
    provider is its fallback for calls outside the kernel's limits.

    Forward provider arguments unchanged: x [T,H], topk_ids/topk_weights [T,K],
    per-expert l1_weights/l2_weights and a live sym_buffer. Optional scales,
    biases, active mask and activation parameters follow the installed CANN
    provider. Return (output [T,H], local expert token counts). Tensor dtypes
    and layouts depend on architecture/quantization; see the bilingual API docs.
    The caller owns buffer lifetime and collective ordering on every EP rank.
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

    auto selects cann_ops_transformer (CANN 9.2).

    Forward the process group and num_experts, num_max_tokens_per_rank,
    num_topk, hidden, intermediate_hidden and quantization options unchanged.
    All ranks must use compatible capacity/layout settings. The returned
    provider object is not cached here; synchronize work before destroy().
    """

    return get_impl_by_name("moe.get_symm_buffer_for_mega_moe", impl)(*args, **kwargs)
