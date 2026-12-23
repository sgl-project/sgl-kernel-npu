"""Ascend DeepGEMM MegaMoE with caller-owned symmetric buffers."""

from functools import lru_cache
from importlib import import_module

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_ARCH35 = {Generation.ARCH35}
_BUFFER = "moe.get_deepgemm_mega_moe_buffer"
_FORWARD = "moe.deepgemm_mega_moe"


@lru_cache(maxsize=None)
def _provider(name):
    module = import_module(name)
    if not hasattr(module, "SymmBuffer") or not hasattr(module, "fp8_fp4_mega_moe"):
        raise ImportError(f"{name} does not provide the Ascend MegaMoE API")
    return module


def _check_buffer(provider, buffer):
    # The two packages register distinct pybind handle types, even on the same EP group.
    if not isinstance(buffer, provider.SymmBuffer):
        raise TypeError(f"Expected a buffer created by {provider.__name__}.SymmBuffer")


@register_impl(_BUFFER, "auto", supported_generations=_ARCH35)
@register_impl(_BUFFER, "deep_gemm", supported_generations=_ARCH35)
def _create_buffer(*args, **kwargs):
    return _new_buffer(_provider("deep_gemm"), *args, **kwargs)


@register_impl(_BUFFER, "deep_gemm_pod", supported_generations=_ARCH35)
def _create_pod_buffer(*args, **kwargs):
    return _new_buffer(_provider("deep_gemm_pod"), *args, **kwargs)


def _new_buffer(provider, *args, base=None, **kwargs):
    if base is not None:
        _check_buffer(provider, base)
    return provider.SymmBuffer(*args, base=base, **kwargs)


@register_operator(_BUFFER)
def get_deepgemm_mega_moe_buffer(
    group,
    num_experts,
    num_max_tokens_per_rank,
    num_topk,
    hidden,
    intermediate_hidden,
    *,
    impl="auto",
    **kwargs,
):
    """Create a collective buffer before graph capture, or a view with base=.

    Use the returned buffer's transform_weights method at load time. Keep the
    buffer alive until all queued work and graph replays have completed.
    """
    return get_impl_by_name(_BUFFER, impl)(
        group,
        num_experts,
        num_max_tokens_per_rank,
        num_topk,
        hidden,
        intermediate_hidden,
        **kwargs,
    )


@register_impl(_FORWARD, "auto", supported_generations=_ARCH35)
@register_impl(_FORWARD, "deep_gemm", supported_generations=_ARCH35)
def _forward(*args, **kwargs):
    return _run(_provider("deep_gemm"), *args, **kwargs)


@register_impl(_FORWARD, "deep_gemm_pod", supported_generations=_ARCH35)
def _pod_forward(*args, **kwargs):
    return _run(_provider("deep_gemm_pod"), *args, **kwargs)


def _run(provider, y, l1_weights, l2_weights, sym_buffer, **kwargs):
    _check_buffer(provider, sym_buffer)
    return provider.fp8_fp4_mega_moe(y, l1_weights, l2_weights, sym_buffer, **kwargs)


@register_operator(_FORWARD)
def deepgemm_mega_moe(y, l1_weights, l2_weights, sym_buffer, *, impl="auto", **kwargs):
    """Run MegaMoE on staged inputs and write the result into y in place.

    Use the same implementation as the buffer. Provider options, including
    shared_routed_post_scale and low_latency, pass through unchanged.
    """
    return get_impl_by_name(_FORWARD, impl)(
        y, l1_weights, l2_weights, sym_buffer, **kwargs
    )
