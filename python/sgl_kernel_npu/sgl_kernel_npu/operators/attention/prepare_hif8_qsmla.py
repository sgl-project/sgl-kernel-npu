# SPDX-License-Identifier: Apache-2.0
"""Prepare a fixed-width HiF8 QSMLA plan from packed KPool indices."""

from ..utils.registry import get_impl_by_name, register_impl, register_operator


@register_impl("attention.prepare_hif8_qsmla", "auto")
@register_impl("attention.prepare_hif8_qsmla", "triton")
def _triton_impl(*args):
    from ...implementation.triton.attention.prepare_hif8_qsmla import prepare_hif8_qsmla

    return prepare_hif8_qsmla(*args)


@register_impl("attention.prepare_hif8_qsmla", "torch_native")
def _torch_native_impl(*args):
    from ...implementation.torch_native.attention.prepare_hif8_qsmla import (
        prepare_hif8_qsmla,
    )

    return prepare_hif8_qsmla(*args)


@register_operator("attention.prepare_hif8_qsmla")
def prepare_hif8_qsmla(
    indices, query_ends, cu_q, used_q, lengths, empty_rows, *, impl="auto"
):
    """Write the caller's stable int32 offsets, live lengths and bool row mask."""
    return get_impl_by_name("attention.prepare_hif8_qsmla", impl)(
        indices, query_ends, cu_q, used_q, lengths, empty_rows
    )
