"""Hash padded three-token PLE windows into 16 partitioned embedding IDs."""

import torch

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

OP = "embedding.ple_window_ids"
_triton_fn = None
_torch_native_fn = None


def can_use_ple_window_ids(
    contexts, request_rows, offsets, multipliers, sizes, head_offsets
) -> bool:
    """Check the two history columns, token positions and sixteen hash partitions."""
    positions = (request_rows, offsets)
    partitions = (multipliers, sizes, head_offsets)
    return not (
        contexts.ndim != 2
        or contexts.stride(1) != 1
        or contexts.shape[1] < 2
        or contexts.dtype not in (torch.int32, torch.int64)
        or request_rows.shape != offsets.shape
        or any(
            t.ndim != 1 or t.dtype not in (torch.int32, torch.int64) for t in positions
        )
        or any(
            t.device != contexts.device or not t.is_contiguous()
            for t in (*positions, *partitions)
        )
        or any(t.dtype != torch.int64 or t.ndim != 1 for t in partitions)
        or (multipliers.numel(), sizes.numel(), head_offsets.numel()) != (3, 16, 16)
    )


@register_impl(OP, "auto", supported_generations={Generation.ARCH22})
@register_impl(OP, "triton", supported_generations={Generation.ARCH22})
def _triton_impl(
    contexts, request_rows, offsets, multipliers, sizes, head_offsets, eos
):
    global _triton_fn
    if not can_use_ple_window_ids(
        contexts, request_rows, offsets, multipliers, sizes, head_offsets
    ):
        raise ValueError(
            "Expected two history columns and contiguous PLE row indices and hash parameters"
        )
    if _triton_fn is None:
        from ...implementation.triton.embedding.ple_window_ids import ple_window_ids

        _triton_fn = ple_window_ids
    return _triton_fn(
        contexts, request_rows, offsets, multipliers, sizes, head_offsets, eos
    )


@register_impl(OP, "torch_native", supported_generations={Generation.ARCH22})
def _torch_native_impl(
    contexts, request_rows, offsets, multipliers, sizes, head_offsets, eos
):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.embedding.ple_window_ids import (
            ple_window_ids,
        )

        _torch_native_fn = ple_window_ids
    return _torch_native_fn(
        contexts, request_rows, offsets, multipliers, sizes, head_offsets, eos
    )


@register_operator(OP)
def ple_window_ids(
    contexts,
    request_rows,
    offsets,
    multipliers,
    sizes,
    head_offsets,
    eos,
    *,
    impl="auto",
):
    """Hash padded three-token PLE windows into 16 partitioned embedding IDs."""
    return get_impl_by_name(OP, impl)(
        contexts, request_rows, offsets, multipliers, sizes, head_offsets, eos
    )
