"""Public looplm dual-bank sparse attention dispatch.

Contract (frozen in design doc V0.2): two KV banks share one softmax. Bank 1
reads the paired cycle-0 slot's paged pool at ``topk_indices``; bank 2 reads
the current layer's paged pool at ``window_indices`` (the causal sliding
window). Both index sets hold logical token positions resolved through
``block_table``. Returns ``(out, softmax_max, softmax_sum)``; the LSE is
``softmax_max + log(softmax_sum)``. Trailing TND rows past
``sum(actual_seq_qlen)`` are padding: computed with clamped reads and masked
to out=0 / max=-inf / sum=0 by every impl.

Implementation notes:
- ``cce`` is the fused CCE kernel (arch35 only): one online pass over both
  banks' candidate tiles, no cross-bank merge. It implements the compiled
  GLM-5.4 surrogate contract (64 heads, D=512, Dr=64, top-2048, window 128,
  bf16) and rejects everything else before launch.
- ``torch_native`` is the independent reference (union softmax via two
  partial attentions + LSE merge).
- ``auto`` resolves to ``cce`` on arch35 and to ``torch_native`` elsewhere.
- This public layer validates structure; the CCE-variant limits are checked
  by the cce impl at launch.
"""

import torch

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_OP = "attention.looplm_dual_bank_sparse_attention"
_torch_native_fn = None


def build_loop_window_indices(positions: torch.Tensor, window: int) -> torch.Tensor:
    """[T] sequence positions -> [T, 1, window] int32 causal-window indices.

    Entry j of row t is ``positions[t] - (window - 1) + j``; entries before
    the sequence start are -1 (masked). All loop layers of a forward pass
    share one result: build once per forward and reuse per layer.
    """
    if window <= 0:
        raise ValueError("window must be positive")
    pos = positions.reshape(-1).long()
    offsets = torch.arange(-(window - 1), 1, dtype=pos.dtype, device=pos.device)
    logical = pos.unsqueeze(1) + offsets.unsqueeze(0)
    return torch.where(logical >= 0, logical, -1).to(torch.int32).unsqueeze(1)


def _check_structure(
    query,
    query_rope,
    prefix_kv,
    prefix_kr,
    current_kv,
    current_kr,
    topk_indices,
    window_indices,
    block_table,
    actual_seq_qlen,
    actual_seq_lengths_kv,
    current_block_table=None,
):
    tokens = query.shape[0]
    if query.dim() != 3 or query_rope.shape[:2] != query.shape[:2]:
        raise ValueError("query must be [T,H,D] and query_rope [T,H,Dr]")
    for name, pool in (("prefix_kv", prefix_kv), ("current_kv", current_kv)):
        if pool.dim() != 4 or pool.shape[2] != 1 or pool.shape[-1] != query.shape[-1]:
            raise ValueError(f"{name} must be [P,Bs,1,D] with D matching the query")
    for name, pool in (("prefix_kr", prefix_kr), ("current_kr", current_kr)):
        if (
            pool.dim() != 4
            or pool.shape[2] != 1
            or pool.shape[-1] != query_rope.shape[-1]
        ):
            raise ValueError(f"{name} must be [P,Bs,1,Dr] with Dr matching query_rope")
    if topk_indices.shape[0] != tokens or window_indices.shape[0] != tokens:
        raise ValueError("index rows must match the query token count")
    if topk_indices.dtype != torch.int32 or window_indices.dtype != torch.int32:
        raise ValueError("indices must be int32")
    if block_table.dim() != 2 or block_table.dtype != torch.int32:
        raise ValueError("block_table must be [B, max_pages] int32")
    batch = block_table.shape[0]
    # The current bank resolves through its own table (the window sub-pool
    # table under hybrid SWA); only the batch dimension has to match, the
    # width may differ from the prefix table.
    if current_block_table is not None:
        if current_block_table.dim() != 2 or current_block_table.dtype != torch.int32:
            raise ValueError("current_block_table must be [B, max_pages_cur] int32")
        if current_block_table.shape[0] != batch:
            raise ValueError("current_block_table must share block_table's batch")
    if actual_seq_qlen.numel() != batch or actual_seq_lengths_kv.numel() != batch:
        raise ValueError("sequence lengths must have one entry per block_table row")


@register_impl(_OP, "auto", supported_generations={Generation.ARCH35})
@register_impl(_OP, "cce", supported_generations={Generation.ARCH35})
def _cce_impl(
    query,
    query_rope,
    prefix_kv,
    prefix_kr,
    current_kv,
    current_kr,
    topk_indices,
    window_indices,
    block_table,
    actual_seq_qlen,
    actual_seq_lengths_kv,
    scale,
    *,
    current_block_table=None,
):
    """Fused CCE kernel (arch35): the compiled GLM-5.4 surrogate contract.

    Requires 64 heads, D=512, Dr=64, top-2048 indices, a 128-wide window and
    bf16 tensors; other configurations stay on torch_native. T=0 returns
    empty tensors without launching. ``current_block_table`` defaults to
    ``block_table`` when both banks address the same page-id space.
    """
    tokens, heads, latent = query.shape
    if tokens == 0:
        out = query.new_empty((0, heads, latent))
        stats = query.new_empty((1, 0, heads), dtype=torch.float32)
        return out, stats, stats.clone()
    if heads != 64:
        raise ValueError("cce backend requires 64 heads")
    if latent != 512 or query_rope.shape[-1] != 64:
        raise ValueError("cce backend requires D=512 and Dr=64")
    if topk_indices.shape[-1] != 2048:
        raise ValueError("cce backend requires top-2048 indices")
    if window_indices.shape[-1] != 128:
        raise ValueError("cce backend requires a 128-wide window")
    for name, tensor in (
        ("query", query),
        ("query_rope", query_rope),
        ("prefix_kv", prefix_kv),
        ("prefix_kr", prefix_kr),
        ("current_kv", current_kv),
        ("current_kr", current_kr),
    ):
        if tensor.dtype != torch.bfloat16:
            raise ValueError(f"cce backend requires bf16 {name}")
    return torch.ops.cce.looplm_dual_bank_sparse_attention(
        query,
        query_rope,
        prefix_kv,
        prefix_kr,
        current_kv,
        current_kr,
        topk_indices,
        window_indices,
        block_table,
        block_table if current_block_table is None else current_block_table,
        actual_seq_qlen,
        actual_seq_lengths_kv,
        scale,
    )


@register_impl(_OP, "auto", supported_generations={Generation.ARCH22})
@register_impl(_OP, "torch_native")
def _torch_native_impl(
    query,
    query_rope,
    prefix_kv,
    prefix_kr,
    current_kv,
    current_kr,
    topk_indices,
    window_indices,
    block_table,
    actual_seq_qlen,
    actual_seq_lengths_kv,
    scale,
    *,
    current_block_table=None,
):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.attention.looplm_dual_bank_sparse_attention import (
            looplm_dual_bank_sparse_attention as torch_native_fn,
        )

        _torch_native_fn = torch_native_fn
    return _torch_native_fn(
        query,
        query_rope,
        prefix_kv,
        prefix_kr,
        current_kv,
        current_kr,
        topk_indices,
        window_indices,
        block_table,
        actual_seq_qlen,
        actual_seq_lengths_kv,
        scale,
        current_block_table=current_block_table,
    )


@register_operator(_OP)
def looplm_dual_bank_sparse_attention(
    query,
    query_rope,
    prefix_kv,
    prefix_kr,
    current_kv,
    current_kr,
    topk_indices,
    window_indices,
    block_table,
    actual_seq_qlen,
    actual_seq_lengths_kv,
    scale,
    *,
    impl="auto",
    current_block_table=None,
):
    """Dual-bank sparse attention: (out [T,H,D], softmax_max [1,T,H], softmax_sum [1,T,H]).

    ``query``/``query_rope`` are bf16 TND rows; pools are PA_BSND bf16;
    indices are int32 logical positions (-1 masked); ``scale`` is a finite
    positive float. forward-only; T=0 returns empty tensors without work.

    ``current_block_table`` is the page table of the **current bank** (the
    window sub-pool table under hybrid SWA). It defaults to ``block_table``,
    which is only correct when both banks share one page-id space; a current
    layer kept in the window sub-pool must pass its own table, otherwise the
    full-length table's page ids are applied to the smaller pool.

    Trailing rows past ``sum(actual_seq_qlen)`` are DP/graph padding: every
    impl computes them with clamped reads and masks their outputs to
    out=0 / softmax_max=-inf / softmax_sum=0, so padded buffers are legal
    inputs and no garbage reaches downstream collectives. Callers may also
    slice the padding away before or after the call.
    """
    _check_structure(
        query,
        query_rope,
        prefix_kv,
        prefix_kr,
        current_kv,
        current_kr,
        topk_indices,
        window_indices,
        block_table,
        actual_seq_qlen,
        actual_seq_lengths_kv,
        current_block_table=current_block_table,
    )
    if not (isinstance(scale, (int, float)) and scale > 0 and scale == scale):
        raise ValueError("scale must be a positive finite number")
    out, m, s = get_impl_by_name(_OP, impl)(
        query,
        query_rope,
        prefix_kv,
        prefix_kr,
        current_kv,
        current_kr,
        topk_indices.reshape(query.shape[0], 1, topk_indices.shape[-1]),
        window_indices.reshape(query.shape[0], 1, window_indices.shape[-1]),
        block_table,
        actual_seq_qlen,
        actual_seq_lengths_kv,
        float(scale),
        current_block_table=current_block_table,
    )
    return (
        out,
        m.unsqueeze(0) if m.dim() == 2 else m,
        s.unsqueeze(0) if s.dim() == 2 else s,
    )
