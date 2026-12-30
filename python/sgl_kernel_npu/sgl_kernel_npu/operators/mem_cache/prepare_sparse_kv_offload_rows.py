"""Sparse KV offload row metadata dispatch."""

import torch

from ..utils.registry import get_impl_by_name, register_impl, register_operator

_triton_fn = None
_torch_native_fn = None


@register_impl("mem_cache.prepare_sparse_kv_offload_rows", "auto")
@register_impl("mem_cache.prepare_sparse_kv_offload_rows", "triton")
def _triton_impl(*args, **kwargs):
    global _triton_fn
    if _triton_fn is None:
        from ...implementation.triton.mem_cache.prepare_sparse_kv_offload_rows import (
            prepare_sparse_kv_offload_rows,
        )

        _triton_fn = prepare_sparse_kv_offload_rows
    return _triton_fn(*args, **kwargs)


@register_impl("mem_cache.prepare_sparse_kv_offload_rows", "torch_native")
def _torch_native_impl(*args, **kwargs):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.mem_cache.prepare_sparse_kv_offload_rows import (
            prepare_sparse_kv_offload_rows,
        )

        _torch_native_fn = prepare_sparse_kv_offload_rows
    return _torch_native_fn(*args, **kwargs)


@register_operator("mem_cache.prepare_sparse_kv_offload_rows")
def prepare_sparse_kv_offload_rows(
    tokens,
    device,
    request_ids,
    seq_lens,
    positions,
    out_cache_loc,
    *,
    request_rows,
    context_len,
    host_capacity,
    query_width=1,
    extend_seq_lens=None,
    extend_prefix_lens=None,
    compact_prefill=False,
    impl="auto",
):
    """Prepare sparse KV offload rows; auto selects Triton.

    Inputs are one-dimensional integer tensors: request_ids and seq_lens have
    batch length; positions and out_cache_loc have token length. Extend lengths
    and prefixes describe prefill rows. tokens and device specify output size
    and device. request_rows, context_len and host_capacity bound validity;
    query_width is the decode width and compact_prefill selects compact layout.
    impl selects auto, triton or torch_native. Returns source, destination,
    token positions (int64) and validity (bool), each of shape [tokens].
    """
    if tokens < 0 or query_width <= 0:
        raise ValueError("tokens must be nonnegative and query_width must be positive")
    batch = request_ids.numel()
    prefill = extend_seq_lens is not None
    if prefill:
        if extend_prefix_lens is None:
            raise ValueError("prefill requires an extend_prefix_lens tensor")
        if tokens and (not batch or (not compact_prefill and tokens % batch)):
            raise ValueError(
                "prefill requires a nonempty batch and padded tokens divisible by batch"
            )
    elif tokens and positions is None:
        raise ValueError("decode requires positions for nonempty token batches")

    requested_device = torch.device(device)
    if request_ids.device.type != requested_device.type or (
        requested_device.index is not None and request_ids.device != requested_device
    ):
        raise ValueError("request_ids must be on the requested output device")
    tensors = [
        ("request_ids", request_ids, batch),
        ("seq_lens", seq_lens, batch),
        ("out_cache_loc", out_cache_loc, tokens),
    ]
    if positions is not None:
        tensors.append(("positions", positions, tokens))
    if prefill:
        if extend_prefix_lens.numel() > batch:
            raise ValueError("extend_prefix_lens must have at most batch entries")
        tensors.extend(
            (
                ("extend_seq_lens", extend_seq_lens, batch),
                ("extend_prefix_lens", extend_prefix_lens, extend_prefix_lens.numel()),
            )
        )
    for name, tensor, size in tensors:
        if tensor.shape != (size,) or tensor.dtype not in (torch.int32, torch.int64):
            raise ValueError(
                f"{name} must be an int32 or int64 tensor of shape ({size},)"
            )
        if tensor.device != request_ids.device:
            raise ValueError(f"{name} must be on the request_ids device")
    fn = get_impl_by_name("mem_cache.prepare_sparse_kv_offload_rows", impl)
    return fn(
        tokens,
        device,
        request_ids,
        seq_lens,
        positions,
        out_cache_loc,
        request_rows=request_rows,
        context_len=context_len,
        host_capacity=host_capacity,
        query_width=query_width,
        extend_seq_lens=extend_seq_lens,
        extend_prefix_lens=extend_prefix_lens,
        compact_prefill=compact_prefill,
    )
