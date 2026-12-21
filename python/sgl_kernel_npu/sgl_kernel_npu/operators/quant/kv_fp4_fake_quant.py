"""Compressed KV fake quantization with independent K and V scales."""

from functools import lru_cache

import torch

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_SINGLE = "quant.fake_quant_compressed_kv"
_PAIR = "quant.fake_quant_compressed_kv_pair"
_ARCHS = {Generation.ARCH22, Generation.ARCH35}


@lru_cache(maxsize=1)
def _load_triton():
    from ...implementation.triton.quant.kv_fp4_fake_quant import launch

    return launch


@lru_cache(maxsize=1)
def _load_torch():
    from ...implementation.torch_native.quant.kv_fp4_fake_quant import round_trip

    return round_trip


def _validate(x):
    if not isinstance(x, torch.Tensor):
        raise TypeError("Expected a torch.Tensor")
    if x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError("Expected bfloat16, float16 or float32")
    if not x.ndim or not x.shape[-1] or x.shape[-1] % 16:
        raise ValueError("Last dimension must be a positive multiple of 16")
    if x.device.type != "npu":
        raise ValueError("Expected an NPU tensor")


@register_impl(_SINGLE, "auto", supported_generations=_ARCHS)
@register_impl(_SINGLE, "triton", supported_generations=_ARCHS)
@register_impl(_PAIR, "auto", supported_generations=_ARCHS)
@register_impl(_PAIR, "triton", supported_generations=_ARCHS)
def _triton(k, v=None):
    return _load_triton()(k, v)


@register_impl(_SINGLE, "torch_native", supported_generations=_ARCHS)
@register_impl(_PAIR, "torch_native", supported_generations=_ARCHS)
def _torch(k, v=None):
    round_trip = _load_torch()
    return round_trip(k) if v is None else (round_trip(k), round_trip(v))


@register_operator(_SINGLE)
def fake_quant_compressed_kv(x, *, impl="auto"):
    """Return a fake-quantized tensor with the input shape and dtype."""
    _validate(x)
    return get_impl_by_name(_SINGLE, impl)(x)


@register_operator(_PAIR)
def fake_quant_compressed_kv_pair(k, v, *, impl="auto"):
    """Process K and V independently in one Triton launch. Widths may differ."""
    _validate(k)
    _validate(v)
    if k.device != v.device or k.dtype != v.dtype:
        raise ValueError("K and V must have the same device and dtype")
    return get_impl_by_name(_PAIR, impl)(k, v)
