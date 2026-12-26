"""Clear invalid attention output rows without copying live rows."""

import torch

from ..utils.registry import get_impl_by_name, register_impl, register_operator

_OP = "attention.zero_invalid_attention_rows_"
_triton_fn = None
_torch_native_fn = None


@register_impl(_OP, "auto")
@register_impl(_OP, "triton")
def _triton_impl(output, row_status, min_valid_slot):
    global _triton_fn
    if _triton_fn is None:
        from ...implementation.triton.attention.zero_invalid_attention_rows import (
            zero_invalid_attention_rows_,
        )

        _triton_fn = zero_invalid_attention_rows_
    return _triton_fn(output, row_status, min_valid_slot)


@register_impl(_OP, "torch_native")
def _torch_native_impl(output, row_status, min_valid_slot):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.attention.zero_invalid_attention_rows import (
            zero_invalid_attention_rows_,
        )

        _torch_native_fn = zero_invalid_attention_rows_
    return _torch_native_fn(output, row_status, min_valid_slot)


@register_operator(_OP)
def zero_invalid_attention_rows_(
    output, row_status, *, min_valid_slot=None, impl="auto"
):
    """Zero invalid query rows of an attention output in place.

    Args:
        output (torch.Tensor): Contiguous writable BF16 or FP16 [tokens, heads, dim].
        row_status (torch.Tensor): Contiguous vector of length tokens on the
            same device. Pass a bool live mask, or pass int32/int64 cache
            locations and set min_valid_slot explicitly.
        min_valid_slot (int | None): First live slot, inclusive. Omit for masks.
        impl (str): "auto" (Triton), "triton" or "torch_native".

    Returns:
        None. Live rows are unchanged. No cache or page layout is assumed.
    """
    if output.ndim != 3 or not output.is_contiguous():
        raise ValueError("output must be contiguous with shape [tokens, heads, dim]")
    if output.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError("output must be float16 or bfloat16")
    if row_status.shape != (output.shape[0],) or not row_status.is_contiguous():
        raise ValueError(
            "row_status must be a contiguous vector with one entry per token"
        )
    if row_status.device != output.device:
        raise ValueError("row_status and output must share a device")
    if row_status.dtype == torch.bool:
        if min_valid_slot is not None:
            raise ValueError("min_valid_slot must be omitted for a live mask")
    elif row_status.dtype in (torch.int32, torch.int64):
        if type(min_valid_slot) is not int or not 0 <= min_valid_slot <= 2**31 - 1:
            raise ValueError("min_valid_slot must be a nonnegative int32 for slot IDs")
    else:
        raise TypeError("row_status must be bool, int32 or int64")
    return get_impl_by_name(_OP, impl)(output, row_status, min_valid_slot)
