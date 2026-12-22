"""Public QSA compressed-KV block-16 FP4 fake quantization with Ascend 950 CCE backend."""

import torch

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_torch_native_single = None
_torch_native_pair = None


def _cce_available() -> bool:
    return hasattr(torch.ops, "cce") and hasattr(torch.ops.cce, "kv_fp4_fake_quant")


@register_impl(
    "quant.fake_quant_compressed_kv",
    "cce",
    supported_generations={Generation.ARCH35},
)
def _cce_single(x: torch.Tensor) -> torch.Tensor:
    return torch.ops.cce.kv_fp4_fake_quant(x)


@register_impl(
    "quant.fake_quant_compressed_kv",
    "auto",
    supported_generations={Generation.ARCH35},
)
def _auto_arch35_single(x: torch.Tensor) -> torch.Tensor:
    if (
        _cce_available()
        and x.device.type == "npu"
        and x.dtype in (torch.bfloat16, torch.float16)
        and x.ndim >= 1
        and x.shape[-1] % 16 == 0
    ):
        return torch.ops.cce.kv_fp4_fake_quant(x)
    return _torch_single(x)


@register_impl(
    "quant.fake_quant_compressed_kv",
    "auto",
    supported_generations={Generation.ARCH22},
)
@register_impl(
    "quant.fake_quant_compressed_kv",
    "torch_native",
    supported_generations={Generation.ARCH22, Generation.ARCH35},
)
def _torch_single(x: torch.Tensor) -> torch.Tensor:
    global _torch_native_single
    if _torch_native_single is None:
        from ...implementation.torch_native.quant.kv_fp4_fake_quant import (
            fake_quant_compressed_kv as ref_fn,
        )

        _torch_native_single = ref_fn
    return _torch_native_single(x)


@register_operator("quant.fake_quant_compressed_kv")
def fake_quant_compressed_kv(x: torch.Tensor, *, impl: str = "auto") -> torch.Tensor:
    """Apply block-16 FP4 E2M1 fake quantization with per-block E4M3FN scale."""
    return get_impl_by_name("quant.fake_quant_compressed_kv", impl)(x)


@register_impl(
    "quant.fake_quant_compressed_kv_pair",
    "cce",
    supported_generations={Generation.ARCH35},
)
def _cce_pair(k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.cce.kv_fp4_fake_quant_pair(k, v)


@register_impl(
    "quant.fake_quant_compressed_kv_pair",
    "auto",
    supported_generations={Generation.ARCH35},
)
def _auto_arch35_pair(
    k: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    if (
        _cce_available()
        and k.device.type == "npu"
        and v.device == k.device
        and k.dtype == v.dtype
        and k.dtype in (torch.bfloat16, torch.float16)
        and k.ndim >= 1
        and v.ndim >= 1
        and k.shape[-1] % 16 == 0
        and v.shape[-1] % 16 == 0
    ):
        return torch.ops.cce.kv_fp4_fake_quant_pair(k, v)
    return _torch_pair(k, v)


@register_impl(
    "quant.fake_quant_compressed_kv_pair",
    "auto",
    supported_generations={Generation.ARCH22},
)
@register_impl(
    "quant.fake_quant_compressed_kv_pair",
    "torch_native",
    supported_generations={Generation.ARCH22, Generation.ARCH35},
)
def _torch_pair(k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    global _torch_native_pair
    if _torch_native_pair is None:
        from ...implementation.torch_native.quant.kv_fp4_fake_quant import (
            fake_quant_compressed_kv_pair as ref_fn,
        )

        _torch_native_pair = ref_fn
    return _torch_native_pair(k, v)


@register_operator("quant.fake_quant_compressed_kv_pair")
def fake_quant_compressed_kv_pair(
    k: torch.Tensor, v: torch.Tensor, *, impl: str = "auto"
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply block-16 FP4 E2M1 fake quantization to a (k, v) pair in a single launch."""
    return get_impl_by_name("quant.fake_quant_compressed_kv_pair", impl)(k, v)
