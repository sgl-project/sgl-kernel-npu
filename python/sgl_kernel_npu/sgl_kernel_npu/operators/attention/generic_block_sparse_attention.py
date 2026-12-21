"""Generic block sparse attention and its CANN scheduling metadata."""

from ..utils.cann import detect_cann_version
from ..utils.registry import get_impl_by_name, register_impl, register_operator

OP = "attention.generic_block_sparse_attention"
METADATA_OP = "attention.generic_block_sparse_attention_metadata"

_cann_ops = None
_native_fn = None


def _load_cann_ops():
    """Load both operators from the same package so their schedules match."""
    global _cann_ops
    if _cann_ops is None:
        version = detect_cann_version()
        if version == "9.2.0":
            from ..._third_party.sgl_ops_transformer import ops
        elif version == "9.3.0":
            from cann_ops_transformer import ops
        else:
            raise RuntimeError(
                f"Generic block sparse attention requires CANN 9.2.0 or 9.3.0, got {version}"
            )
        _cann_ops = ops
    return _cann_ops


@register_impl(METADATA_OP, "auto")
@register_impl(METADATA_OP, "cann_ops_transformer")
def _cann_metadata(*args, **kwargs):
    return _load_cann_ops().generic_block_sparse_attention_metadata(*args, **kwargs)


@register_operator(METADATA_OP)
def generic_block_sparse_attention_metadata(
    sparse_block_idx,
    sparse_block_count,
    num_heads_q,
    num_heads_kv,
    head_dim,
    block_shape,
    *,
    cu_seqlens_q=None,
    cu_seqlens_kv=None,
    seqused_q=None,
    seqused_kv=None,
    max_seqlen_q=-1,
    max_seqlen_kv=-1,
    layout_q="TND",
    layout_kv="PA_BBND",
    layout_sparse_pattern=4,
    mask_mode=1,
    quant_mode=0,
    softmax_precision=1,
    win_left=-1,
    win_right=-1,
    residual_block_mode=0,
    is_consistent_topk=False,
    impl="auto",
):
    """Build an int32 [1024] schedule for generic_block_sparse_attention.

    Use the same block counts, lengths and modes in both calls.
    sparse_block_idx (Tensor): int32 [Hkv,G,K], sorted KV block IDs per query block.
    sparse_block_count (Tensor): int32 [Hkv,G], valid IDs in each row.
    num_heads_q, num_heads_kv (int): Query and KV head counts.
    head_dim (int): Logical width of each head.
    block_shape (list[int]): Query and KV tokens per block.
    cu_seqlens_q, cu_seqlens_kv (Tensor or None): int64 [B+1] TND boundaries.
    seqused_q, seqused_kv (Tensor or None): int32 [B] valid lengths.
    max_seqlen_q, max_seqlen_kv (int): Sequence capacities, -1 if unspecified.
    layout_q (str): TND, BSND or BNSD.
    layout_kv (str): Same as Q, or PA_BBND or PA_BNBD for paged KV.
    layout_sparse_pattern (int): 4 shares block IDs by KV head.
    mask_mode (int): 0 unmasked, 1 right-aligned causal, 3 union.
    quant_mode (int): 0 for floating point, otherwise a CANN quantization mode.
    softmax_precision (int): 0 for high precision, 1 for low precision.
    win_left, win_right (int): Reserved window bounds, both -1.
    residual_block_mode (int): 1 adds the partial KV tail outside the ID list.
    is_consistent_topk (bool): Whether query blocks share a TopK limit per head.
    impl (str): auto selects cann_ops_transformer.
    """
    return get_impl_by_name(METADATA_OP, impl)(
        sparse_block_idx,
        sparse_block_count,
        num_heads_q,
        num_heads_kv,
        head_dim,
        block_shape,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_kv=cu_seqlens_kv,
        seqused_q=seqused_q,
        seqused_kv=seqused_kv,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_kv=max_seqlen_kv,
        layout_q=layout_q,
        layout_kv=layout_kv,
        layout_sparse_pattern=layout_sparse_pattern,
        mask_mode=mask_mode,
        quant_mode=quant_mode,
        softmax_precision=softmax_precision,
        win_left=win_left,
        win_right=win_right,
        residual_block_mode=residual_block_mode,
        is_consistent_topk=is_consistent_topk,
    )


@register_impl(OP, "auto")
@register_impl(OP, "cann_ops_transformer")
def _cann_impl(*args, **kwargs):
    ops = _load_cann_ops()
    if kwargs.get("metadata") is None:
        raise ValueError("Pass the output of generic_block_sparse_attention_metadata")
    return ops.generic_block_sparse_attention(*args, **kwargs)


@register_impl(OP, "torch_native")
def _native_impl(*args, **kwargs):
    global _native_fn
    if _native_fn is None:
        from ...implementation.torch_native.attention.generic_block_sparse_attention import (
            generic_block_sparse_attention,
        )

        _native_fn = generic_block_sparse_attention
    return _native_fn(*args, **kwargs)


@register_operator(OP)
def generic_block_sparse_attention(
    q,
    k,
    v,
    sparse_block_idx,
    sparse_block_count,
    block_shape,
    *,
    metadata=None,
    attn_mask=None,
    q_dequant_scale=None,
    k_dequant_scale=None,
    v_dequant_scale=None,
    p_quant_scale=None,
    cu_seqlens_q=None,
    cu_seqlens_kv=None,
    seqused_q=None,
    seqused_kv=None,
    block_table=None,
    layout_q="TND",
    layout_kv="PA_BBND",
    layout_sparse_pattern=4,
    softmax_scale=0.0,
    mask_mode=1,
    quant_mode=0,
    dst_type_max=0.0,
    softmax_precision=1,
    win_left=-1,
    win_right=-1,
    return_softmax_lse=False,
    residual_block_mode=0,
    is_consistent_topk=False,
    attention_out_dtype=None,
    impl="auto",
):
    """Attend to selected KV blocks and return the output and optional FP32 LSE.

    q (Tensor): FP16/BF16 [T,Hq,D], [B,S,Hq,D] or [B,Hq,S,D] before quantization.
    k, v (Tensor): Same layouts with Hkv heads, or paged [P,128,Hkv,D] or
        [P,Hkv,128,D]. Quantized dtypes and scale shapes depend on quant_mode.
    sparse_block_idx (Tensor): int32 [Hkv,G,K], sorted KV block IDs per query block.
    sparse_block_count (Tensor): int32 [Hkv,G], valid IDs in each row.
    block_shape (list[int]): Query and KV tokens per block.
    metadata (Tensor or None): int32 [1024] schedule, required by CANN.
    attn_mask (Tensor or None): int32 [Hkv,G,K*block_shape[1]] for union mode.
    q_dequant_scale, k_dequant_scale, v_dequant_scale (Tensor or None):
        For INT8 with paged KV, FP32 q.shape[:-1], [P,Hkv,128] and [Hkv,D].
        See the API table for dense KV, FP4 and FP8 scale layouts.
    p_quant_scale (Tensor or None): FP32 [1] probability scale for modes 6 and 7.
    cu_seqlens_q, cu_seqlens_kv (Tensor or None): int64 [B+1] TND boundaries.
    seqused_q, seqused_kv (Tensor or None): int32 [B] valid lengths.
    block_table (Tensor or None): int32 [B,max_pages] physical page IDs.
    layout_q (str): TND, BSND or BNSD.
    layout_kv (str): Same as Q, or PA_BBND or PA_BNBD for paged KV.
    layout_sparse_pattern (int): 4 shares block IDs by KV head.
    softmax_scale (float): QK multiplier, 0 selects 1/sqrt(D).
    mask_mode (int): 0 unmasked, 1 right-aligned causal, 3 union.
    quant_mode (int): 0 for floating point, otherwise a CANN quantization mode.
    dst_type_max (float): CX for mode 4, otherwise 0.
    softmax_precision (int): 0 for high precision, 1 for low precision.
    win_left, win_right (int): Reserved window bounds, both -1.
    return_softmax_lse (bool): Return log-sum-exp instead of an empty tensor.
    residual_block_mode (int): 1 adds the partial KV tail outside the ID list.
    is_consistent_topk (bool): Whether query blocks share a TopK limit per head.
    attention_out_dtype (torch.dtype or None): Output dtype for quantized inputs.
    impl (str): auto selects cann_ops_transformer. torch_native checks paged
        TND attention in FP32.
    """
    return get_impl_by_name(OP, impl)(
        q,
        k,
        v,
        sparse_block_idx,
        sparse_block_count,
        block_shape,
        metadata=metadata,
        attn_mask=attn_mask,
        q_dequant_scale=q_dequant_scale,
        k_dequant_scale=k_dequant_scale,
        v_dequant_scale=v_dequant_scale,
        p_quant_scale=p_quant_scale,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_kv=cu_seqlens_kv,
        seqused_q=seqused_q,
        seqused_kv=seqused_kv,
        block_table=block_table,
        layout_q=layout_q,
        layout_kv=layout_kv,
        layout_sparse_pattern=layout_sparse_pattern,
        softmax_scale=softmax_scale,
        mask_mode=mask_mode,
        quant_mode=quant_mode,
        dst_type_max=dst_type_max,
        softmax_precision=softmax_precision,
        win_left=win_left,
        win_right=win_right,
        return_softmax_lse=return_softmax_lse,
        residual_block_mode=residual_block_mode,
        is_consistent_topk=is_consistent_topk,
        attention_out_dtype=attention_out_dtype,
    )
