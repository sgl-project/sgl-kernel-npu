"""Public operators for fused compressed-KV FP4 round-trip fake quantization."""

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

__all__ = ["fake_quant_compressed_kv", "fake_quant_compressed_kv_pair"]

_kv_fp4_triton_mod = None
_kv_fp4_torch_mod = None


def _get_triton_mod():
    global _kv_fp4_triton_mod
    if _kv_fp4_triton_mod is None:
        from ...implementation.triton.quant import kv_fp4_fake_quant as mod

        _kv_fp4_triton_mod = mod
    return _kv_fp4_triton_mod


def _get_torch_mod():
    global _kv_fp4_torch_mod
    if _kv_fp4_torch_mod is None:
        from ...implementation.torch_native.quant import kv_fp4_fake_quant as mod

        _kv_fp4_torch_mod = mod
    return _kv_fp4_torch_mod


@register_impl(
    "quant.fake_quant_compressed_kv",
    "auto",
    supported_generations={Generation.ARCH22, Generation.ARCH35},
)
@register_impl(
    "quant.fake_quant_compressed_kv",
    "triton",
    supported_generations={Generation.ARCH22, Generation.ARCH35},
)
def _fake_quant_compressed_kv_triton(x):
    return _get_triton_mod().fake_quant_compressed_kv(x)


@register_impl(
    "quant.fake_quant_compressed_kv",
    "torch_native",
    supported_generations={Generation.ARCH22, Generation.ARCH35},
)
def _fake_quant_compressed_kv_torch(x):
    return _get_torch_mod().fake_quant_compressed_kv(x)


@register_operator("quant.fake_quant_compressed_kv")
def fake_quant_compressed_kv(x, *, impl="auto"):
    """Apply per-16 E4M3FN-scaled FP4 E2M1 round-trip fake quantization."""
    return get_impl_by_name("quant.fake_quant_compressed_kv", impl)(x)


@register_impl(
    "quant.fake_quant_compressed_kv_pair",
    "auto",
    supported_generations={Generation.ARCH22, Generation.ARCH35},
)
@register_impl(
    "quant.fake_quant_compressed_kv_pair",
    "triton",
    supported_generations={Generation.ARCH22, Generation.ARCH35},
)
def _fake_quant_compressed_kv_pair_triton(k, v):
    return _get_triton_mod().fake_quant_compressed_kv_pair(k, v)


@register_impl(
    "quant.fake_quant_compressed_kv_pair",
    "torch_native",
    supported_generations={Generation.ARCH22, Generation.ARCH35},
)
def _fake_quant_compressed_kv_pair_torch(k, v):
    return _get_torch_mod().fake_quant_compressed_kv_pair(k, v)


@register_operator("quant.fake_quant_compressed_kv_pair")
def fake_quant_compressed_kv_pair(k, v, *, impl="auto"):
    """Apply fused per-16 E4M3FN-scaled FP4 E2M1 round-trip to (k, v) in one kernel."""
    return get_impl_by_name("quant.fake_quant_compressed_kv_pair", impl)(k, v)
