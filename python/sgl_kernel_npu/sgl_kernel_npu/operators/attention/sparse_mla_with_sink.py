"""Sparse latent attention with per-head learnable sinks."""

import math

import torch

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_OP = "attention.sparse_mla_with_sink"
_flash = _triton = _native = None


def _checked(fn, *, accelerated=False):
    def checked(
        query,
        key,
        query_rope,
        key_rope,
        indices,
        lengths,
        sink,
        scale_value,
        *,
        actual_seq_lengths_query,
        actual_seq_lengths_kv,
        block_table=None,
    ):
        if (
            isinstance(scale_value, bool)
            or not isinstance(scale_value, (float, int))
            or not math.isfinite(scale_value)
        ):
            raise ValueError("scale_value must be finite")
        if accelerated and query.device.type != "npu":
            raise ValueError("accelerated attention requires NPU tensors")
        if query.ndim != 3 or query.shape[-1] != 512 or query.dtype != torch.bfloat16:
            raise ValueError("expected BF16 query [T,H,512]")
        t, h, _ = query.shape
        if not (1 <= h <= 64 or h == 128):
            raise ValueError("expected query head count in 1..64 or 128")
        q_ends, kv_lens = actual_seq_lengths_query, actual_seq_lengths_kv
        if (
            q_ends is None
            or kv_lens is None
            or q_ends.ndim != 1
            or kv_lens.shape != q_ends.shape
        ):
            raise ValueError("expected matching sequence length vectors [B]")
        batch = q_ends.numel()
        if t and not batch:
            raise ValueError("nonempty query requires sequence lengths")
        if key.ndim != (3 if block_table is None else 4) or key.shape[-2:] != (1, 512):
            raise ValueError("expected single-head TND or paged KV")
        metadata = (indices, lengths, q_ends, kv_lens)
        if block_table is not None:
            if (
                block_table.ndim != 2
                or block_table.shape[0] != batch
                or (t and not block_table.shape[1])
            ):
                raise ValueError(
                    "expected block_table [B,N] with pages for live queries"
                )
            page_size = key.shape[1]
            if page_size % 16 or not 16 <= page_size <= 1024:
                raise ValueError("page size must be a multiple of 16 in [16,1024]")
            metadata += (block_table,)
        if query_rope.shape != (t, h, 64) or key_rope.shape != (*key.shape[:-1], 64):
            raise ValueError("expected separate 64-channel rotary components")
        if sink.shape != (h,) or sink.dtype != torch.float32:
            raise ValueError("expected FP32 sink per local head")
        if indices.ndim != 2 or indices.shape[0] != t or lengths.shape != (t,):
            raise ValueError("expected indices [T,K] and lengths [T]")
        for x in (key, query_rope, key_rope):
            if x.dtype != query.dtype or x.device != query.device:
                raise ValueError(
                    "KV and rotary components must match query dtype and device"
                )
        for x in metadata:
            if x.dtype != torch.int32 or x.device != query.device:
                raise ValueError("expected int32 metadata on the query device")
        if sink.device != query.device:
            raise ValueError("sink must be on query device")
        if not t or not indices.shape[1]:
            return torch.zeros_like(query, memory_format=torch.contiguous_format)
        if not key.numel():
            raise ValueError("nonempty attention requires KV storage")
        return fn(
            query,
            key,
            query_rope,
            key_rope,
            indices,
            lengths,
            sink,
            float(scale_value),
            actual_seq_lengths_query=actual_seq_lengths_query,
            actual_seq_lengths_kv=actual_seq_lengths_kv,
            block_table=block_table,
        )

    return checked


def _accelerated(fn):
    return _checked(fn, accelerated=True)


@register_impl(_OP, "auto", supported_generations={Generation.ARCH22})
@register_impl(_OP, "triton", supported_generations={Generation.ARCH22})
@_accelerated
def _arch22(
    query,
    key,
    query_rope,
    key_rope,
    indices,
    lengths,
    sink,
    scale_value,
    *,
    actual_seq_lengths_query,
    actual_seq_lengths_kv,
    block_table=None,
):
    global _flash, _triton
    if _flash is None:
        from ...implementation.triton.attention import sparse_mla_with_sink as _triton
        from .sparse_flash_attention import sparse_flash_attention as _flash

    key = key.contiguous()
    lengths = lengths.contiguous()
    out, maximum, total = _flash(
        query,
        key,
        key,
        _triton.mask_indices(indices, lengths),
        scale_value,
        query_rope=query_rope,
        key_rope=key_rope,
        layout_query="TND",
        layout_kv="TND" if block_table is None else "PA_BSND",
        block_table=block_table,
        actual_seq_lengths_query=actual_seq_lengths_query,
        actual_seq_lengths_kv=actual_seq_lengths_kv,
        sparse_mode=0,
        attention_mode=2,
        return_softmax_lse=True,
    )
    return _triton.apply_sink(out, maximum, total, sink, lengths)


@register_impl(_OP, "auto", supported_generations={Generation.ARCH35})
@register_impl(_OP, "triton", supported_generations={Generation.ARCH35})
@_accelerated
def _arch35(*args, **kwargs):
    global _triton
    if _triton is None:
        from ...implementation.triton.attention import sparse_mla_with_sink as _triton
    return _triton.sparse_mla_arch35(*args, **kwargs)


@register_impl(_OP, "torch_native")
@_checked
def _reference(*args, **kwargs):
    global _native
    if _native is None:
        from ...implementation.torch_native.attention.sparse_mla_with_sink import (
            sparse_mla_with_sink as _native,
        )
    return _native(*args, **kwargs)


@register_operator(_OP)
def sparse_mla_with_sink(
    query,
    key,
    query_rope,
    key_rope,
    indices,
    lengths,
    sink,
    scale_value,
    *,
    actual_seq_lengths_query,
    actual_seq_lengths_kv,
    block_table=None,
    impl="auto",
):
    """BF16 TND latent attention, returning [T,H,512] before value projection.

    Args:
        query: BF16 [T,H,512] with H in 1..64 or 128.
        key: BF16 shared KV [S,1,512] or paged [P,L,1,512], L a multiple of 16 up to 1024.
        query_rope: BF16 rotary query [T,H,64].
        key_rope: BF16 rotary key with key's last dimension replaced by 64.
        indices: Int32 [T,K] unique causal request-local positions per live prefix.
        lengths: Int32 [T] valid prefix lengths in [0,K]. Empty rows return zero.
        sink: Finite FP32 [H] zero-value logits in natural log units.
        scale_value: Finite float multiplying QK scores before adding the sink.
        actual_seq_lengths_query: Int32 [B] cumulative query ends, ending at T.
        actual_seq_lengths_kv: Int32 [B] cumulative KV ends or paged request sizes.
        block_table: Optional int32 [B,N] page IDs. None selects TND KV.
        impl: "auto" (default, selects "triton"), "triton" or "torch_native".

    Returns:
        Contiguous BF16 latent output [T,H,512].
    """
    return get_impl_by_name(_OP, impl)(
        query,
        key,
        query_rope,
        key_rope,
        indices,
        lengths,
        sink,
        scale_value,
        actual_seq_lengths_query=actual_seq_lengths_query,
        actual_seq_lengths_kv=actual_seq_lengths_kv,
        block_table=block_table,
    )
