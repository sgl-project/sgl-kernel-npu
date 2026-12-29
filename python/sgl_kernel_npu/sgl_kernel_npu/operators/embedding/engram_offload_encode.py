"""Public interface for engram_offload_encode."""

import torch

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_triton_fn = None
_torch_native_fn = None


@register_impl(
    "embedding.engram_offload_encode", "auto", supported_generations={Generation.ARCH35}
)
@register_impl(
    "embedding.engram_offload_encode",
    "triton",
    supported_generations={Generation.ARCH35},
)
def _triton_impl(*args, **kwargs):
    global _triton_fn
    if _triton_fn is None:
        from ...implementation.triton.embedding.engram_offload_encode import (
            engram_offload_encode,
        )

        _triton_fn = engram_offload_encode
    return _triton_fn(*args, **kwargs)


@register_impl(
    "embedding.engram_offload_encode",
    "torch_native",
    supported_generations={Generation.ARCH35},
)
def _torch_native_impl(*args, **kwargs):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.embedding.engram_offload_encode import (
            engram_offload_encode,
        )

        _torch_native_fn = engram_offload_encode
    return _torch_native_fn(*args, **kwargs)


@register_operator("embedding.engram_offload_encode")
def engram_offload_encode(
    ids, owners, out, count_ptr, *, table_rows, rows_per_slot, block_off, impl="auto"
):
    """Encode Engram lookup IDs into a preallocated entry buffer on Ascend 950.

    Args:
        ids: Strided int64 [T, C] logical IDs.
        owners: Optional contiguous int64 vector mapping chunks to pool ranks.
        out: Contiguous int64 vector with room for T*C entries. Its tail is preserved.
        count_ptr: Contiguous int32 [1] receiving T*C.
        table_rows: Number of rows per chunk.
        rows_per_slot: Number of entries per rank.
        block_off: Table offset within a rank in entries.
        impl: "auto" selects Triton. Use "torch_native" for comparison.

    Returns:
        None. Writes out and count_ptr in place. Negative IDs and out-of-range
        owner indices map to entry zero.
    """
    if ids.ndim != 2 or ids.dtype != torch.int64:
        raise ValueError("ids must be int64 [T, C]")
    if any(type(n) is not int for n in (table_rows, rows_per_slot, block_off)):
        raise TypeError("table_rows, rows_per_slot and block_off must be integers")
    if not (
        0 < table_rows <= rows_per_slot and 0 <= block_off <= rows_per_slot - table_rows
    ):
        raise ValueError("table must fit within a slot")
    if owners is not None and (
        owners.ndim != 1
        or owners.dtype != torch.int64
        or not owners.is_contiguous()
        or owners.device != ids.device
        or not owners.numel()
    ):
        raise ValueError(
            "owners must be a nonempty contiguous int64 vector on the ids device"
        )
    if (
        out.ndim != 1
        or out.dtype != torch.int64
        or out.numel() < ids.numel()
        or not out.is_contiguous()
        or out.device != ids.device
    ):
        raise ValueError(
            "out must be a contiguous int64 vector with capacity for all ids on the ids device"
        )
    if (
        count_ptr.shape != (1,)
        or count_ptr.dtype != torch.int32
        or count_ptr.device != ids.device
        or ids.numel() > 2147483647
    ):
        raise ValueError(
            "count_ptr must be int32 [1] on the ids device and the count must fit int32"
        )
    return get_impl_by_name("embedding.engram_offload_encode", impl)(
        ids,
        owners,
        out,
        count_ptr,
        table_rows=table_rows,
        rows_per_slot=rows_per_slot,
        block_off=block_off,
    )
