"""Compressed KV fake quantization with independent K and V scales."""

import torch

from ..utils.registry import get_impl_by_name, register_impl, register_operator

_OP = "quant.fake_quant_compressed_kv"
_triton_fn = None
_torch_native_fn = None


def _validate(x):
    if not isinstance(x, torch.Tensor):
        raise TypeError("Expected a torch.Tensor")
    if x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError("Expected bfloat16, float16 or float32")
    if not x.ndim or not x.shape[-1] or x.shape[-1] % 16:
        raise ValueError("Last dimension must be a positive multiple of 16")
    if x.device.type != "npu":
        raise ValueError("Expected an NPU tensor")


@register_impl(_OP, "auto")
@register_impl(_OP, "triton")
def _triton(k, v=None):
    global _triton_fn
    if _triton_fn is None:
        from ...implementation.triton.quant.kv_fp4_fake_quant import (
            fake_quant_compressed_kv_triton,
        )

        _triton_fn = fake_quant_compressed_kv_triton
    return _triton_fn(k, v)


@register_impl(_OP, "torch_native")
def _torch(k, v=None):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.quant.kv_fp4_fake_quant import round_trip

        _torch_native_fn = round_trip
    if v is None:
        return _torch_native_fn(k)
    return _torch_native_fn(k), _torch_native_fn(v)


@register_operator(_OP)
def fake_quant_compressed_kv(k, v=None, *, impl="auto"):
    """Apply FP4 fake quantization to one compressed KV tensor or a K/V pair.

    Each input uses an independent E4M3FN scale for every 16 consecutive
    values along the last dimension. Values are rounded to E2M1 and
    dequantized. Both conversions round to nearest with ties to even.

    Args:
        k (torch.Tensor): Single input or keys. A finite FP16, BF16 or FP32
            NPU tensor of shape [..., Dk] with Dk a positive multiple of 16.
        v (torch.Tensor, optional): Values of shape [..., Dv] on the same device
            and with the same dtype as k. Values must be finite and Dv must
            be a positive multiple of 16. The two input shapes may differ.
        impl (str): Backend name. The default "auto" selects "triton".
            Use "torch_native" for the unfused PyTorch implementation.

    Returns:
        torch.Tensor or tuple[torch.Tensor, torch.Tensor]: A single output
        when v is None, otherwise (ko, vo). Each output preserves its
        input's shape, dtype and device.
    """
    _validate(k)
    if v is not None:
        _validate(v)
        if k.device != v.device or k.dtype != v.dtype:
            raise ValueError("K and V must have the same device and dtype")
    return get_impl_by_name(_OP, impl)(k, v)
