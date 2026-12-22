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
    """Apply FP4 fake quantization to compressed KV data.

    Each group of 16 consecutive values along the last dimension uses its own
    E4M3FN scale. Values are rounded to E2M1 and dequantized. Both conversions
    round to nearest with ties to even.

    Args:
        x (torch.Tensor): Finite FP16, BF16 or FP32 NPU tensor of shape
            [..., D], where D is a positive multiple of 16.
        impl (str): Backend name. The default "auto" selects "triton".
            Use "torch_native" for the unfused PyTorch implementation.

    Returns:
        torch.Tensor: Output with the shape, dtype and device of x.
    """
    _validate(x)
    return get_impl_by_name(_SINGLE, impl)(x)


@register_operator(_PAIR)
def fake_quant_compressed_kv_pair(k, v, *, impl="auto"):
    """Apply FP4 fake quantization independently to compressed keys and values.

    Each group of 16 values along the last dimension has its own E4M3FN
    scale. Both tensors use the same E2M1 rounding and dequantization rules
    as fake_quant_compressed_kv.

    Args:
        k (torch.Tensor): Finite FP16, BF16 or FP32 NPU tensor of shape
            [..., Dk], where Dk is a positive multiple of 16.
        v (torch.Tensor): Finite tensor of shape [..., Dv] on the same device
            and with the same dtype as k. Dv must be a positive multiple of
            16. The two input shapes may differ.
        impl (str): Backend name. The default "auto" selects "triton".
            "torch_native" processes the two inputs separately.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Each output preserves the shape,
        dtype and device of its corresponding input.
    """
    _validate(k)
    _validate(v)
    if k.device != v.device or k.dtype != v.dtype:
        raise ValueError("K and V must have the same device and dtype")
    return get_impl_by_name(_PAIR, impl)(k, v)
