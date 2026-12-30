"""Public mapped engram gather operator and backend registration."""

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_triton_fn = None
_torch_native_fn = None


@register_impl(
    "embedding.mapped_engram_gather", "auto", supported_generations={Generation.ARCH22}
)
@register_impl(
    "embedding.mapped_engram_gather",
    "triton",
    supported_generations={Generation.ARCH22},
)
def _triton_impl(bases, ids, rows_per_owner, num_rows, dim, group, fp8):
    global _triton_fn
    if _triton_fn is None:
        from ...implementation.triton.embedding.engram_mapped_gather import (
            mapped_engram_gather,
        )

        _triton_fn = mapped_engram_gather
    return _triton_fn(bases, ids, rows_per_owner, num_rows, dim, group, fp8)


@register_impl(
    "embedding.mapped_engram_gather",
    "torch_native",
    supported_generations={Generation.ARCH22},
)
def _torch_native_impl(bases, ids, rows_per_owner, num_rows, dim, group, fp8):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.embedding.engram_mapped_gather import (
            mapped_engram_gather,
        )

        _torch_native_fn = mapped_engram_gather
    return _torch_native_fn(bases, ids, rows_per_owner, num_rows, dim, group, fp8)


@register_operator("embedding.mapped_engram_gather")
def mapped_engram_gather(
    bases, ids, rows_per_owner, num_rows, dim, group, fp8, *, impl="auto"
):
    """Gather INT8/E4M3FN engram rows by address and rescale with their E8M0 scales.

    Args:
        bases (Tensor): Either an int64 [num_owners] tensor of per-owner base
            addresses on the ids device (mapped-host contract; triton only),
            or uint8 storage [num_owners, rows_per_owner, dim + dim // group]
            (both implementations). Default: Required.
        ids (Tensor): int32/int64 [tokens, cols] NPU ids; values outside
            [0, num_rows) produce zero rows. Default: Required.
        rows_per_owner (int): Table rows per owner region. Default: Required.
        num_rows (int): Valid table rows. Default: Required.
        dim (int): Row payload width in bytes, a positive power of two.
            Default: Required.
        group (int): Rows per E8M0 scale; must divide dim. Default: Required.
        fp8 (bool): True decodes E4M3FN payload bytes, False decodes INT8.
            Default: Required.
        impl (str): auto selects triton; torch_native requires the uint8
            storage form. Default: 'auto'.

    Returns:
        bf16 [*ids.shape, dim] rows decoded to FP32 and scaled per group,
        newly allocated on the device of ids. Inputs are not modified.
    """
    return get_impl_by_name("embedding.mapped_engram_gather", impl)(
        bases, ids, rows_per_owner, num_rows, dim, group, fp8
    )
