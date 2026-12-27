"""Prepare a fixed-width speculative window and the draft anchor column."""

import torch

from ..utils.registry import get_impl_by_name, register_impl, register_operator

_OP = "speculative.build_uniform_verify_window"
_triton_fn = None
_torch_native_fn = None


@register_impl(_OP, "auto")
@register_impl(_OP, "triton")
def _triton_impl(*args):
    global _triton_fn
    if _triton_fn is None:
        from ...implementation.triton.speculative.build_uniform_verify_window import (
            build_uniform_verify_window,
        )

        _triton_fn = build_uniform_verify_window
    return _triton_fn(*args)


@register_impl(_OP, "torch_native")
def _torch_native_impl(*args):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.speculative.build_uniform_verify_window import (
            build_uniform_verify_window,
        )

        _torch_native_fn = build_uniform_verify_window
    return _torch_native_fn(*args)


@register_operator(_OP)
def build_uniform_verify_window(
    req_pool_indices,
    req_to_token,
    prefix_lens,
    bonus_tokens,
    *,
    positions_out,
    anchor_out,
    impl="auto",
):
    """Gather virtual slots, fill positions and set the first draft column.

    All tensors must be on one device. Outputs must have disjoint storage
    from each other and from the inputs. The two widths can differ.

    Args:
        req_pool_indices: Int32 or int64 [batch] request rows.
        req_to_token: Int32 [requests, context] virtual slot table.
        prefix_lens: Int32 or int64 [batch] start columns.
        bonus_tokens: Int32 or int64 [batch] draft anchors.
        positions_out: Writable int64 [batch, width] with width in [1, 64].
        anchor_out: Writable int64 [batch, draft_width], draft_width >= 1.
            Only column zero is updated. Both outputs may have row padding.
        impl: "auto" (Triton on NPU), "triton" or "torch_native".

    Returns:
        Contiguous int32 [batch * width] slots in request-major order.
        An out-of-range row or column yields slot zero. Positions are
        always prefix_lens plus the verify column, without clipping.
    """
    batch = req_pool_indices.numel()
    if req_to_token.ndim != 2 or not req_to_token.numel():
        raise ValueError("req_to_token must be a nonempty matrix")
    if req_to_token.dtype != torch.int32:
        raise TypeError("req_to_token must be int32")
    for vector in (req_pool_indices, prefix_lens, bonus_tokens):
        if vector.shape != (batch,):
            raise ValueError("expected matching request, prefix and bonus vectors")
        if vector.dtype not in (torch.int32, torch.int64):
            raise TypeError("request, prefix and bonus vectors must be int32 or int64")
    for output in (positions_out, anchor_out):
        if output.ndim != 2 or output.shape[0] != batch or not output.shape[1]:
            raise ValueError("outputs must be matrices with one row per request")
        if output.dtype != torch.int64:
            raise TypeError("outputs must be int64")
        if output.stride(1) < 1 or output.stride(0) <= (
            output.shape[1] - 1
        ) * output.stride(1):
            raise ValueError("outputs must have non-overlapping rows")
    if positions_out.shape[1] > 64:
        raise ValueError("verify width must not exceed 64")
    for tensor in (
        req_pool_indices,
        prefix_lens,
        bonus_tokens,
        positions_out,
        anchor_out,
    ):
        if tensor.device != req_to_token.device:
            raise ValueError("all inputs and outputs must be on the same device")
    if batch:
        storage = {
            value.untyped_storage().data_ptr()
            for value in (req_pool_indices, req_to_token, prefix_lens, bonus_tokens)
        }
        for output in (positions_out, anchor_out):
            address = output.untyped_storage().data_ptr()
            if address in storage:
                raise ValueError("outputs must have disjoint storage")
            storage.add(address)
    return get_impl_by_name(_OP, impl)(
        req_pool_indices,
        req_to_token,
        prefix_lens,
        bonus_tokens,
        positions_out,
        anchor_out,
    )
