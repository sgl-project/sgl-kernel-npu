import torch

from ..utils.generation import Generation, get_hardware
from ..utils.registry import get_impl_by_name, register_impl, register_operator

OP = "norm.qsa_rmsnorm_mrope"

# The Triton kernel normalizes a whole head in one tile.
_MAX_HEAD_DIM = 128

_triton_fn = None
_torch_native_fn = None


def can_use_qsa_rmsnorm_mrope(
    input_dtype, weight_dtype, rope_dim: int, head_dim: int = _MAX_HEAD_DIM
) -> bool:
    """Check dtypes, head width and rotary width before gathering RoPE rows."""
    return (
        input_dtype == weight_dtype == torch.bfloat16
        and 2 <= rope_dim <= head_dim <= _MAX_HEAD_DIM
        and (rope_dim & (rope_dim - 1)) == 0
    )


@register_impl(OP, "auto")
@register_impl(OP, "triton")
def _triton_impl(
    tensor,
    weight,
    cos_sin,
    eps,
    mrope_section,
    rope_dim,
    positions,
    *,
    output_dtype=None,
    cache=None,
    cache_slots=None,
):
    global _triton_fn
    if tensor.ndim != 3:
        raise ValueError("QSA norm+RoPE input must be [tokens, heads, head_dim]")
    if not can_use_qsa_rmsnorm_mrope(
        tensor.dtype, weight.dtype, rope_dim, head_dim=tensor.shape[-1]
    ):
        raise ValueError(
            f"Triton supports head dimensions up to {_MAX_HEAD_DIM}. "
            "Input and weight must be BF16. The rotary width must be a power "
            "of two between 2 and the head dimension."
        )
    if _triton_fn is None:
        from ...implementation.triton.norm.qsa_rmsnorm_mrope import qsa_rmsnorm_mrope

        _triton_fn = qsa_rmsnorm_mrope
    return _triton_fn(
        tensor,
        weight,
        cos_sin,
        eps,
        mrope_section,
        rope_dim,
        positions,
        output_dtype=output_dtype,
        cache=cache,
        cache_slots=cache_slots,
    )


@register_impl(OP, "torch_native")
def _torch_native_impl(
    tensor,
    weight,
    cos_sin,
    eps,
    mrope_section,
    rope_dim,
    positions,
    *,
    output_dtype=None,
    cache=None,
    cache_slots=None,
):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.norm.qsa_rmsnorm_mrope import (
            qsa_rmsnorm_mrope,
        )

        _torch_native_fn = qsa_rmsnorm_mrope
    return _torch_native_fn(
        tensor,
        weight,
        cos_sin,
        eps,
        mrope_section,
        rope_dim,
        positions,
        output_dtype=output_dtype,
        cache=cache,
        cache_slots=cache_slots,
    )


@register_operator(OP)
def qsa_rmsnorm_mrope(
    tensor,
    weight,
    cos_sin,
    eps,
    mrope_section,
    rope_dim,
    positions=None,
    *,
    output_dtype=None,
    cache=None,
    cache_slots=None,
    impl="auto",
):
    """Apply RMSNorm and rotate the first R features of each head.

    tensor (Tensor): BF16 [T,H,D] input with unit last stride. Triton supports
        head widths D <= 128.
    weight (Tensor): Contiguous BF16 [D] offset for the scale (1 + weight).
    cos_sin (Tensor): BF16/FP32 cosines followed by sines, with unit last stride.
        Pass [T,R] text rows, [3,T,R] gathered axis rows or a [P,R] lookup table.
    eps (float): Added to the mean square before taking its inverse square root.
    mrope_section (list[int]): Three interleaved axis widths. Ignored for text.
    rope_dim (int): Rotary width R, a power of two from 2 through D.
    positions (Tensor or None): int32/int64 [3,T] indices in [-P,P) for table
        lookup. None (default) uses the supplied rows directly.
    output_dtype: None keeps BF16. On arch35, torch.float8_e4m3fn converts
        the BF16 result with unit scale and saturation at +/-448.
    cache: Writable contiguous E4M3 [S,1,D] for direct FP8 key stores.
    cache_slots: Integer [T] slot IDs, required with cache. Out-of-range slots
        are skipped. Only dummy slots may repeat.
    impl (str): "auto" (default) selects "triton". "torch_native" runs the reference.

    Returns cache itself for direct stores or a [T,H,D] tensor otherwise.
    """
    if output_dtype not in (None, torch.float8_e4m3fn):
        raise ValueError("QSA output_dtype must be None or torch.float8_e4m3fn")
    if output_dtype is not None and get_hardware().generation != Generation.ARCH35:
        raise ValueError("QSA E4M3 output requires arch35")
    if (cache is None) != (cache_slots is None):
        raise ValueError("QSA cache and cache_slots must be supplied together")
    if cache is not None:
        if (
            output_dtype != torch.float8_e4m3fn
            or tensor.ndim != 3
            or tensor.shape[1] != 1
            or cache.ndim != 3
            or not cache.shape[0]
            or cache.shape[1:] != tensor.shape[1:]
            or cache.dtype != output_dtype
            or cache.device != tensor.device
            or not cache.is_contiguous()
        ):
            raise ValueError(
                "QSA direct stores require a contiguous E4M3 [S,1,D] cache"
            )
        if (
            cache_slots.shape != (tensor.shape[0],)
            or cache_slots.dtype not in (torch.int32, torch.int64)
            or cache_slots.device != tensor.device
            or not cache_slots.is_contiguous()
        ):
            raise ValueError(
                "QSA direct stores require one contiguous integer slot per key"
            )
    return get_impl_by_name(OP, impl)(
        tensor,
        weight,
        cos_sin,
        eps,
        mrope_section,
        rope_dim,
        positions,
        output_dtype=output_dtype,
        cache=cache,
        cache_slots=cache_slots,
    )
