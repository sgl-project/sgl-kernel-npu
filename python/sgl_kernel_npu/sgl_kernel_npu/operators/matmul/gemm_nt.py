from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_ARCH35 = {Generation.ARCH35}


@register_impl("matmul.gemm_nt", "auto", supported_generations=_ARCH35)
@register_impl("matmul.gemm_nt", "deep_gemm", supported_generations=_ARCH35)
def _gemm_nt(a, b, group_ends=None):
    from ...implementation.deep_gemm.matmul import gemm_nt

    return gemm_nt(a, b, group_ends)


@register_impl("matmul.gemm_nt", "torch_native", supported_generations=_ARCH35)
def _gemm_nt_ref(a, b, group_ends=None):
    from ...implementation.torch_native.matmul.gemm_nt import gemm_nt

    return gemm_nt(a, b, group_ends)


@register_operator("matmul.gemm_nt")
def gemm_nt(a, b, group_ends=None, *, impl="auto"):
    """Multiply A by B transposed, optionally partitioning A by cumulative row ends.

    Use BF16 tensors or (data, scales) pairs. Scaled operands store FP8 or
    packed FP4 data and one FP32 scale per 32 logical K elements.

    Args:
        a: Activations with logical shape [M, K].
        b: Weights [N, K], or [G, N, K] when group_ends is supplied.
        group_ends: Optional int32 [G] exclusive row ends. Values must be
            nondecreasing multiples of 256 with the last value equal to M.
        impl: "auto" selects "deep_gemm" on arch35. Use "torch_native" for reference.

    Returns:
        BF16 output [M, N].
    """
    return get_impl_by_name("matmul.gemm_nt", impl)(a, b, group_ends)


@register_impl("matmul.einsum_bhr_hdr", "auto", supported_generations=_ARCH35)
@register_impl("matmul.einsum_bhr_hdr", "deep_gemm", supported_generations=_ARCH35)
def _einsum_bhr_hdr(a, b):
    from ...implementation.deep_gemm.matmul import einsum_bhr_hdr

    return einsum_bhr_hdr(a, b)


@register_impl("matmul.einsum_bhr_hdr", "torch_native", supported_generations=_ARCH35)
def _einsum_bhr_hdr_ref(a, b):
    from ...implementation.torch_native.matmul.gemm_nt import einsum_bhr_hdr

    return einsum_bhr_hdr(a, b)


@register_operator("matmul.einsum_bhr_hdr")
def einsum_bhr_hdr(a, b, *, impl="auto"):
    """Project each head independently with the equation bhr,hdr->bhd.

    Both operands must be BF16 tensors or (FP8 data, FP32 scales) pairs
    with one scale per 32 elements along R.

    Args:
        a: Activations [B, H, R].
        b: Per-head weights [H, D, R].
        impl: "auto" selects "deep_gemm" on arch35. Use "torch_native" for reference.

    Returns:
        BF16 output [B, H, D].
    """
    return get_impl_by_name("matmul.einsum_bhr_hdr", impl)(a, b)
