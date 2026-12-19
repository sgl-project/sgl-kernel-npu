"""Dynamic expert-replica selection for routed Top-K outputs."""

import torch

from ..utils.registry import get_impl_by_name, register_impl, register_operator

_triton_fn = None
_torch_native_fn = None


@register_impl("moe.dynamic_eplb_map", "auto")
@register_impl("moe.dynamic_eplb_map", "triton")
def _triton_impl(*args, **kwargs):
    global _triton_fn
    if _triton_fn is None:
        from ...implementation.triton.moe.dynamic_eplb_map import dynamic_eplb_map

        _triton_fn = dynamic_eplb_map
    return _triton_fn(*args, **kwargs)


@register_impl("moe.dynamic_eplb_map", "torch_native")
def _torch_native_impl(*args, **kwargs):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.moe.dynamic_eplb_map import dynamic_eplb_map

        _torch_native_fn = dynamic_eplb_map
    return _torch_native_fn(*args, **kwargs)


def _check_inputs(
    topk_ids,
    topk_weights,
    logical_to_physical,
    replica_counts,
    rank_invariant,
    samples,
    num_token_non_padded,
    count_buf,
    replica_offsets,
):
    integers = (torch.int32, torch.int64)
    for tensor in (
        topk_weights,
        logical_to_physical,
        replica_counts,
        samples,
        num_token_non_padded,
        count_buf,
        replica_offsets,
    ):
        if tensor is not None and tensor.device != topk_ids.device:
            raise ValueError("all tensors must be on the same device")
    if topk_ids.ndim != 2 or topk_ids.shape != topk_weights.shape:
        raise ValueError("topk_ids and topk_weights must match in shape [tokens, k]")
    if not 1 <= topk_ids.shape[1] <= 16:
        raise ValueError("routed top-k must be between 1 and 16")
    if topk_ids.dtype != torch.int32 or topk_weights.dtype != torch.float32:
        raise TypeError("expected int32 topk_ids and float32 topk_weights")
    if topk_weights.requires_grad:
        raise ValueError("dynamic_eplb_map is inference only")
    if replica_offsets is not None:
        if not (
            logical_to_physical.ndim == 1
            and logical_to_physical.is_contiguous()
            and 0 < replica_counts.numel() <= logical_to_physical.numel() <= 512
        ):
            raise ValueError("compact mapping requires 1 to 512 contiguous replica IDs")
        if replica_offsets.dtype != torch.int32:
            raise TypeError("replica_offsets must be int32")
        if (
            replica_offsets.shape != replica_counts.shape
            or not replica_offsets.is_contiguous()
        ):
            raise ValueError(
                "replica_offsets must be contiguous and match replica_counts"
            )
        experts = replica_counts.numel()
    elif logical_to_physical.ndim == 2 and logical_to_physical.numel():
        experts = logical_to_physical.shape[0]
        if logical_to_physical.stride(1) != 1:
            raise ValueError("routing matrices must have unit inner stride")
    else:
        raise ValueError(
            "expected a nonempty matrix or compact mapping with replica_offsets"
        )
    for matrix in (topk_ids, topk_weights):
        if matrix.numel() and matrix.stride(1) != 1:
            raise ValueError("routing matrices must have unit inner stride")
    if (
        logical_to_physical.dtype not in integers
        or replica_counts.dtype not in integers
    ):
        raise TypeError("logical_to_physical and replica_counts must be int32 or int64")
    if replica_counts.shape != (experts,) or not replica_counts.is_contiguous():
        raise ValueError(
            "replica_counts must be a contiguous vector with one entry per expert"
        )
    if not isinstance(rank_invariant, bool):
        raise TypeError("rank_invariant must be a bool")
    if rank_invariant != (samples is None):
        raise ValueError("provide samples exactly when rank_invariant is False")
    if samples is not None:
        if samples.dtype != torch.int32:
            raise TypeError("samples must be int32")
        if samples.shape != (topk_ids.numel(),) or not samples.is_contiguous():
            raise ValueError("samples must be a contiguous vector of length tokens * k")
    if num_token_non_padded is not None:
        if num_token_non_padded.dtype not in integers:
            raise TypeError("num_token_non_padded must be int32 or int64")
        if num_token_non_padded.numel() != 1:
            raise ValueError("num_token_non_padded must have one element")
    if count_buf is not None:
        if count_buf.dtype != torch.int32:
            raise TypeError("count_buf must be int32")
        if (
            count_buf.ndim != 1
            or not count_buf.is_contiguous()
            or count_buf.numel() == 0
        ):
            raise ValueError("count_buf must be a nonempty contiguous vector")


@register_operator("moe.dynamic_eplb_map")
def dynamic_eplb_map(
    topk_ids,
    topk_weights,
    logical_to_physical,
    replica_counts,
    *,
    rank_invariant=False,
    samples=None,
    num_token_non_padded=None,
    count_buf=None,
    replica_offsets=None,
    impl="auto",
):
    """Select physical experts, zero padding weights and optionally count routes.

    This is dynamic routing after Top-K, before appending shared slots. It
    neither draws random numbers nor applies a routing scale. For each slot,
    the sample (or token row) modulo the replica count selects a table column.

    Args:
        topk_ids (torch.Tensor): int32 [tokens, k] logical IDs, 1 <= k <= 16.
            A padding ID of -1 indexes the last logical expert as in PyTorch.
        topk_weights (torch.Tensor): float32 [tokens, k] routing weights.
        logical_to_physical (torch.Tensor): int32/int64 [experts, copies] table
            or a contiguous vector of at most 512 physical IDs, concatenating
            each expert's valid prefix in order. Update it with replica_counts.
        replica_counts (torch.Tensor): Contiguous int32/int64 [experts] valid
            prefix sizes in [1, copies]. Matrices must have unit inner stride.
        rank_invariant (bool): Use the token row instead of samples. Default False.
        samples (torch.Tensor | None): Flat int32 [tokens * k] draws in [0, 65536),
            including padded rows. Required unless rank_invariant is True.
        num_token_non_padded (torch.Tensor | None): Single int32/int64 live row
            count. Defaults to all rows.
        count_buf (torch.Tensor | None): Optional contiguous int32 [physical]
            counter incremented in place for every live route. Must not alias inputs.
        replica_offsets (torch.Tensor | None): Contiguous int32 [experts] start
            offsets for a compact vector, or None for a dense table. Offsets
            are the exclusive prefix sum of replica_counts.
        impl (str): "auto" (Triton on NPU), "triton" or "torch_native".

    Returns:
        New int32 physical IDs and float32 weights, both [tokens, k]. Padding
        rows retain mapped IDs, have zero weights and do not update count_buf.
    """
    _check_inputs(
        topk_ids,
        topk_weights,
        logical_to_physical,
        replica_counts,
        rank_invariant,
        samples,
        num_token_non_padded,
        count_buf,
        replica_offsets,
    )
    impl_fn = get_impl_by_name("moe.dynamic_eplb_map", impl)
    return impl_fn(
        topk_ids,
        topk_weights,
        logical_to_physical,
        replica_counts,
        rank_invariant=rank_invariant,
        samples=samples,
        num_token_non_padded=num_token_non_padded,
        count_buf=count_buf,
        replica_offsets=replica_offsets,
    )
