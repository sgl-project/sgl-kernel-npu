from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_ARCH35 = {Generation.ARCH35}


@register_impl("moe.bf16_mega_gate", "auto", supported_generations=_ARCH35)
@register_impl("moe.bf16_mega_gate", "deep_gemm", supported_generations=_ARCH35)
def _bf16_mega_gate(x, weight, topk, bias=None, routed_scaling_factor=1.0):
    from ...implementation.deep_gemm.moe import bf16_mega_gate

    return bf16_mega_gate(x, weight, topk, bias, routed_scaling_factor)


@register_impl("moe.bf16_mega_gate", "torch_native", supported_generations=_ARCH35)
def _bf16_mega_gate_ref(x, weight, topk, bias=None, routed_scaling_factor=1.0):
    from ...implementation.torch_native.moe.mega_gate import bf16_mega_gate

    return bf16_mega_gate(x, weight, topk, bias, routed_scaling_factor)


@register_operator("moe.bf16_mega_gate")
def bf16_mega_gate(
    x, weight, topk, bias=None, routed_scaling_factor=1.0, *, impl="auto"
):
    """Project activations and return expert IDs and normalized routing weights.

    Args:
        x: BF16 activations [T, H].
        weight: BF16 router weights [E, H].
        topk: Number of experts per token, up to min(E, 32).
        bias: Optional FP32 [E] correction used only for selection.
        routed_scaling_factor: Multiplier applied after normalization.
        impl: "auto" selects "deep_gemm" on arch35. Use "torch_native" for reference.

    Returns:
        A pair of int64 expert IDs and FP32 scaled weights, both [T, topk].
    """
    return get_impl_by_name("moe.bf16_mega_gate", impl)(
        x, weight, topk, bias, routed_scaling_factor
    )
