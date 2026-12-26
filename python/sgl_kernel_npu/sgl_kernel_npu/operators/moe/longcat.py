import torch

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator


@register_impl("moe.longcat_inverse", "auto", supported_generations=[Generation.ARCH35])
@register_impl(
    "moe.longcat_inverse", "triton", supported_generations=[Generation.ARCH35]
)
def _inverse_triton(ids):
    from ...implementation.triton.moe.longcat import inverse

    return inverse(ids)


@register_impl("moe.longcat_inverse", "torch_native")
def _inverse_torch_native(ids):
    from ...implementation.torch_native.moe.longcat import inverse

    return inverse(ids)


@register_operator("moe.longcat_inverse")
def longcat_inverse(ids, *, impl="auto"):
    """Map 16 x 12 dynamic expert IDs to 10 expert-major batches. Identity IDs use zero row 160."""
    if (
        ids.shape != (16, 12)
        or ids.dtype not in (torch.int32, torch.int64)
        or not ids.is_contiguous()
    ):
        raise ValueError("Expected contiguous integer IDs [16, 12]")
    return get_impl_by_name("moe.longcat_inverse", impl)(ids)


@register_impl(
    "moe.longcat_swiglu_quant", "auto", supported_generations=[Generation.ARCH35]
)
@register_impl(
    "moe.longcat_swiglu_quant", "triton", supported_generations=[Generation.ARCH35]
)
def _fixed_swi_triton(gate_up):
    from ...implementation.triton.moe.longcat import fixed_swi

    return fixed_swi(gate_up)


@register_impl("moe.longcat_swiglu_quant", "torch_native")
def _fixed_swi_torch_native(gate_up):
    from ...implementation.torch_native.moe.longcat import fixed_swi

    return fixed_swi(gate_up)


@register_operator("moe.longcat_swiglu_quant")
def longcat_swiglu_quant(gate_up, *, impl="auto"):
    """Transpose BF16 [16, 10*4096] to expert-major SwiGLU and return E4M3 [160, 2048] and FP32 scales [160, 16]."""
    if (
        gate_up.shape != (16, 40960)
        or gate_up.dtype != torch.bfloat16
        or not gate_up.is_contiguous()
    ):
        raise ValueError("Expected contiguous BF16 gate/up [16, 40960]")
    return get_impl_by_name("moe.longcat_swiglu_quant", impl)(gate_up)
