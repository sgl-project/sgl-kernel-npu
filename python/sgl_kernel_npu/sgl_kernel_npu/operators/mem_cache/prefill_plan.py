"""Build the host and optional device row plan for sparse KV prefill."""

import torch

from ..utils.registry import get_impl_by_name, register_impl, register_operator

_OP = "mem_cache.prefill_plan"


_triton_fn = None
_torch_native_fn = None


@register_impl(_OP, "auto")
@register_impl(_OP, "triton")
def _triton_impl(*args, **kwargs):
    global _triton_fn
    if _triton_fn is None:
        from ...implementation.triton.mem_cache.prefill_plan import prefill_plan

        _triton_fn = prefill_plan
    return _triton_fn(*args, **kwargs)


@register_impl(_OP, "torch_native")
def _torch_native_impl(*args, **kwargs):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.mem_cache.prefill_plan import prefill_plan

        _torch_native_fn = prefill_plan
    return _torch_native_fn(*args, **kwargs)


@register_operator(_OP)
def prefill_plan(
    requests,
    lengths,
    table,
    total,
    max_length,
    request_rows,
    context_len,
    *,
    current_metadata=None,
    current_valid=None,
    max_current_width=0,
    impl="auto"
):
    """Build the host and optional device row plan for sparse KV prefill."""
    batch = requests.numel()
    if requests.shape != (batch,) or lengths.shape != (batch,):
        raise ValueError(
            "requests and lengths must be one-dimensional with the same size"
        )
    for tensor in (requests, lengths, table):
        if tensor.device != table.device or tensor.dtype not in (
            torch.int32,
            torch.int64,
        ):
            raise ValueError(
                "requests, lengths and table must be integer tensors on the table device"
            )
    if table.ndim != 2 or not (
        0 < request_rows <= table.size(0) and 0 < context_len <= table.size(1)
    ):
        raise ValueError("request_rows and context_len must bound the request table")
    if min(total, max_length, max_current_width) < 0 or (
        total and (not batch or not max_length)
    ):
        raise ValueError("invalid total or launch width")
    if (current_metadata is None) != (current_valid is None):
        raise ValueError("current_metadata and current_valid must be supplied together")
    if current_metadata is not None:
        if (
            current_metadata.shape != (4 * batch,)
            or current_metadata.dtype != torch.int64
            or not current_metadata.is_contiguous()
            or current_valid.ndim != 1
            or current_valid.dtype != torch.bool
            or current_metadata.device != table.device
            or current_valid.device != table.device
        ):
            raise ValueError(
                "current metadata must be contiguous int64 [4*B] and validity must be bool [N]"
            )
        if current_valid.numel() and (not batch or not max_current_width):
            raise ValueError(
                "nonempty current metadata needs a positive max_current_width"
            )
    return get_impl_by_name(_OP, impl)(
        requests,
        lengths,
        table,
        total,
        max_length,
        request_rows,
        context_len,
        current_metadata=current_metadata,
        current_valid=current_valid,
        max_current_width=max_current_width,
    )
