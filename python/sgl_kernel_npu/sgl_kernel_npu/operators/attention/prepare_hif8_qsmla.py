# SPDX-License-Identifier: Apache-2.0
"""Prepare a fixed-width HiF8 QSMLA plan from packed KPool indices."""

from ..utils.registry import get_impl_by_name, register_impl, register_operator

_triton_fn = None
_torch_native_fn = None


@register_impl("attention.prepare_hif8_qsmla", "auto")
@register_impl("attention.prepare_hif8_qsmla", "triton")
def _triton_impl(*args):
    global _triton_fn
    if _triton_fn is None:
        from ...implementation.triton.attention.prepare_hif8_qsmla import (
            prepare_hif8_qsmla,
        )

        _triton_fn = prepare_hif8_qsmla
    return _triton_fn(*args)


@register_impl("attention.prepare_hif8_qsmla", "torch_native")
def _torch_native_impl(*args):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.attention.prepare_hif8_qsmla import (
            prepare_hif8_qsmla,
        )

        _torch_native_fn = prepare_hif8_qsmla
    return _torch_native_fn(*args)


@register_operator("attention.prepare_hif8_qsmla")
def prepare_hif8_qsmla(
    indices, query_ends, cu_q, used_q, lengths, empty_rows, *, impl="auto"
) -> None:
    """Prepare fixed-width KPool inputs in place. ``auto`` selects ``triton``.

    All tensors must be contiguous on one device, with T a multiple of B.
    indices is int32 [T, 1, K] with negative padding (1 <= K <= 4096).
    query_ends is int32 or int64 [B] with cumulative live query counts.

    Writes physical offsets to cu_q (int32 [B+1]), live query counts to
    used_q (int32 [B]), valid key counts to lengths (int32 [T, 1]) and
    zero-length flags to empty_rows (bool [T, 1, 1]). Returns None.
    Use ``impl="torch_native"`` for the eager reference.
    """
    return get_impl_by_name("attention.prepare_hif8_qsmla", impl)(
        indices, query_ends, cu_q, used_q, lengths, empty_rows
    )
