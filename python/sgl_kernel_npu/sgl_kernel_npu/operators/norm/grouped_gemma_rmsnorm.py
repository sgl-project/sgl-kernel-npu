"""Public grouped Gemma RMSNorm with independent backend implementations."""

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator
from ..utils.tilelang_utils import tilelang_available

_grouped_gemma_rmsnorm_tilelang_mod = None
_grouped_gemma_rmsnorm_triton_fn = None
_grouped_gemma_rmsnorm_torch_fn = None
SUPPORTS_GENERAL_SHAPES = True


def _get_tilelang_mod():
    global _grouped_gemma_rmsnorm_tilelang_mod
    if _grouped_gemma_rmsnorm_tilelang_mod is None:
        from ...implementation.tilelang.norm import grouped_gemma_rmsnorm as mod

        _grouped_gemma_rmsnorm_tilelang_mod = mod
    return _grouped_gemma_rmsnorm_tilelang_mod


@register_impl(
    "norm.grouped_gemma_rmsnorm",
    "auto",
    supported_generations={Generation.ARCH35},
)
def _grouped_gemma_rmsnorm_auto_arch35(x, weight, group_size, eps):
    if tilelang_available():
        mod = _get_tilelang_mod()
        if mod.can_run_grouped_gemma_rmsnorm(x, weight, group_size, eps):
            return mod.grouped_gemma_rmsnorm(x, weight, group_size, eps)
    return _grouped_gemma_rmsnorm_triton(x, weight, group_size, eps)


@register_impl(
    "norm.grouped_gemma_rmsnorm",
    "tilelang",
    supported_generations={Generation.ARCH35},
)
def _grouped_gemma_rmsnorm_tilelang(x, weight, group_size, eps):
    return _get_tilelang_mod().grouped_gemma_rmsnorm(x, weight, group_size, eps)


@register_impl(
    "norm.grouped_gemma_rmsnorm",
    "auto",
    supported_generations={Generation.ARCH22},
)
@register_impl(
    "norm.grouped_gemma_rmsnorm",
    "triton",
    supported_generations={Generation.ARCH22, Generation.ARCH35},
)
def _grouped_gemma_rmsnorm_triton(x, weight, group_size, eps):
    global _grouped_gemma_rmsnorm_triton_fn
    if _grouped_gemma_rmsnorm_triton_fn is None:
        from ...implementation.triton.norm.grouped_gemma_rmsnorm import (
            grouped_gemma_rmsnorm,
        )

        _grouped_gemma_rmsnorm_triton_fn = grouped_gemma_rmsnorm
    return _grouped_gemma_rmsnorm_triton_fn(x, weight, group_size, eps)


@register_impl(
    "norm.grouped_gemma_rmsnorm",
    "torch_native",
    supported_generations={Generation.ARCH22, Generation.ARCH35},
)
def _grouped_gemma_rmsnorm_torch(x, weight, group_size, eps):
    global _grouped_gemma_rmsnorm_torch_fn
    if _grouped_gemma_rmsnorm_torch_fn is None:
        from ...implementation.torch_native.norm.grouped_gemma_rmsnorm import (
            grouped_gemma_rmsnorm,
        )

        _grouped_gemma_rmsnorm_torch_fn = grouped_gemma_rmsnorm
    return _grouped_gemma_rmsnorm_torch_fn(x, weight, group_size, eps)


@register_operator("norm.grouped_gemma_rmsnorm")
def grouped_gemma_rmsnorm(x, weight, group_size, eps, *, impl="auto"):
    """Normalize independent groups of width group_size and scale by FP32 (1 + weight).

    x is contiguous BF16 [R, G*D] and weight is contiguous BF16 [G*D], both on
    the same NPU, with positive integer group_size D dividing x.shape[1] and
    finite positive eps. Return a new BF16 tensor shaped as x, without modifying
    either input. auto prefers the TileLang implementation on arch35 when
    hardware alignment constraints are satisfied and falls back to Triton.

    torch_native is an independent reference; it may synchronize and is not
    a graph fallback.
    """
    return get_impl_by_name("norm.grouped_gemma_rmsnorm", impl)(
        x, weight, group_size, eps
    )


grouped_gemma_rmsnorm.SUPPORTS_GENERAL_SHAPES = True
