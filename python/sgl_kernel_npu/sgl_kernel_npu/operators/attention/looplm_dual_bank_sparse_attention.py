"""Public looplm dual-bank sparse attention dispatch.

Contract (frozen in design doc V0.2): two KV banks share one softmax. Bank 1
reads the paired cycle-0 slot's paged pool at ``topk_indices``; bank 2 reads
the current layer's paged pool at ``window_indices`` (the causal sliding
window). Both index sets hold logical token positions resolved through
``block_table``. Returns ``(out, softmax_max, softmax_sum)`` or, with
``return_stats=False``, ``out`` alone; the LSE is
``softmax_max + log(softmax_sum)``. ``actual_seq_qlen`` holds cumulative
query lengths (inclusive row ends). Trailing TND rows past
``actual_seq_qlen[-1]`` are padding: computed with clamped reads and masked
to out=0 / max=-inf / sum=0 by every impl.

Implementation notes:
- ``cce`` is the fused CCE kernel (arch35 only): one online pass over both
  banks' candidate tiles, no cross-bank merge. It implements the compiled
  GLM-5.4 surrogate contract (64 heads, D=512, Dr=64, top-2048, window 128)
  and rejects everything else before launch. KV is bf16, or the arch35
  fp8_e4m3 packed record (latent | rope | per-128 scales) selected purely from
  the pool dtype, so this callable does not change.
- ``torch_native`` is the independent reference (union softmax via two
  partial attentions + LSE merge); it is available on arch35 only.
- ``auto`` resolves to ``cce`` on arch35; other architectures are unsupported.
- This public layer validates structure; the CCE-variant limits are checked
  by the cce impl at launch.
"""

import math

import torch

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_OP = "attention.looplm_dual_bank_sparse_attention"
_torch_native_fn = None

# fp8 KV: ONE packed record per token, the arch35 DSA layout
#   [latent 512B e4m3 | rope 128B bf16 | 4 x fp32 scale]
# so `*_kv` is the whole record and `*_kr` is empty.
_FP8_KV_DTYPES = (torch.uint8, torch.float8_e4m3fn)
_FP8_RECORD_BYTES = 656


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
    kv_fp8 = prefix_kv.dtype in _FP8_KV_DTYPES
    if kv_fp8:
        for name, pool in (("prefix_kv", prefix_kv), ("current_kv", current_kv)):
            if (
                pool.dim() != 4
                or pool.shape[2] != 1
                or pool.shape[-1] != _FP8_RECORD_BYTES
            ):
                raise ValueError(
                    f"{name} must be the {_FP8_RECORD_BYTES}-byte packed fp8 record "
                    f"[P,Bs,1,{_FP8_RECORD_BYTES}]"
                )
            if pool.dtype not in _FP8_KV_DTYPES:
                raise ValueError(
                    f"both KV pools must share one fp8 dtype: {name}={pool.dtype}"
                )
        # The rope and the per-128 scales live inside the record.
        for name, rope in (("prefix_kr", prefix_kr), ("current_kr", current_kr)):
            if rope.numel() != 0:
                raise ValueError(
                    f"fp8 KV carries rope inside the record; {name} must be empty"
                )
    else:
        for name, pool in (("prefix_kv", prefix_kv), ("current_kv", current_kv)):
            if (
                pool.dim() != 4
                or pool.shape[2] != 1
                or pool.shape[-1] != query.shape[-1]
            ):
                raise ValueError(f"{name} must be [P,Bs,1,D] with D matching the query")
        for name, pool in (("prefix_kr", prefix_kr), ("current_kr", current_kr)):
            if (
                pool.dim() != 4
                or pool.shape[2] != 1
                or pool.shape[-1] != query_rope.shape[-1]
            ):
                raise ValueError(
                    f"{name} must be [P,Bs,1,Dr] with Dr matching query_rope"
                )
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
    return_stats=True,
    enable_split_k=False,
):
    """Fused CCE kernel (arch35): the compiled GLM-5.4 surrogate contract.

    Requires 64 heads, D=512, Dr=64, top-2048 indices, a 128-wide window and
    bf16 tensors; other configurations stay on torch_native. T=0 returns
    empty tensors without launching. ``current_block_table`` defaults to
    ``block_table`` when both banks address the same page-id space.
    ``return_stats=False`` skips the softmax max/sum outputs (and their
    allocations); ``out`` is bit-identical either way.

    ``enable_split_k`` selects the decode tile parallelization: ``False`` (the
    default) runs the original single-pass form, ``True`` splits each token's
    bank-1 tile stream across several jobs and merges them with one extra
    vector kernel. Both forms are compiled into each KV variant (fp8 and bf16),
    so the switch only changes the launch; the split form's output differs from
    the single pass only by fp32 summation order.
    """
    tokens, heads, latent = query.shape
    if tokens == 0:
        out = query.new_empty((0, heads, latent))
        stats = query.new_empty((1, 0, heads), dtype=torch.float32)
        return out if not return_stats else (out, stats, stats.clone())
    if heads != 64:
        raise ValueError("cce backend requires 64 heads")
    if latent != 512 or query_rope.shape[-1] != 64:
        raise ValueError("cce backend requires D=512 and Dr=64")
    if topk_indices.shape[-1] != 2048:
        raise ValueError("cce backend requires top-2048 indices")
    if window_indices.shape[-1] != 128:
        raise ValueError("cce backend requires a 128-wide window")
    for name, tensor in (("query", query), ("query_rope", query_rope)):
        if tensor.dtype != torch.bfloat16:
            raise ValueError(f"cce backend requires bf16 {name}")
    kv_fp8 = prefix_kv.dtype in _FP8_KV_DTYPES
    if not kv_fp8:
        for name, tensor in (
            ("prefix_kv", prefix_kv),
            ("prefix_kr", prefix_kr),
            ("current_kv", current_kv),
            ("current_kr", current_kr),
        ):
            if tensor.dtype != torch.bfloat16:
                raise ValueError(f"cce backend requires bf16 {name}")
    elif prefix_kv.dtype != current_kv.dtype:
        raise ValueError("both fp8 KV pools must use the same dtype")
    # The public layer already hands [T, 1, K] / [T, 1, W] views. The split-K
    # switch is the last argument of every variant and applies to both KV
    # dtypes; with `False` the launch is the original single-pass one.
    args = (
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
        bool(enable_split_k),
    )
    if kv_fp8:
        # Same callable surface; the packed record moves the dequant into the
        # fp8 kernel variant (see the cce operator's design notes).
        if not return_stats:
            return torch.ops.cce.looplm_dual_bank_sparse_attention_fp8.out_only(*args)
        return torch.ops.cce.looplm_dual_bank_sparse_attention_fp8(*args)
    if not return_stats:
        return torch.ops.cce.looplm_dual_bank_sparse_attention.out_only(*args)
    return torch.ops.cce.looplm_dual_bank_sparse_attention(*args)


@register_impl(_OP, "torch_native", supported_generations={Generation.ARCH35})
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
    return_stats=True,
    enable_split_k=False,
):
    # ``enable_split_k`` is a kernel-side parallelization choice: the reference
    # is one exact pass either way, so it is accepted and ignored here.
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
        return_stats=return_stats,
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
    return_stats=True,
    enable_split_k=False,
):
    """Dual-bank sparse attention: (out [T,H,D], softmax_max [1,T,H], softmax_sum [1,T,H]).

    ``query``/``query_rope`` are bf16 TND rows; pools are PA_BSND bf16, or
    the arch35 fp8_e4m3 packed record ``[P,Bs,1,656]`` with empty ``*_kr``
    tensors (latent, rope and the four per-128 scales all live in the record);
    indices are int32 logical positions (-1 masked); ``scale`` is a finite
    positive float. forward-only; T=0 returns empty tensors without work.

    ``actual_seq_qlen`` holds CUMULATIVE query lengths: entry b is the
    inclusive end of request b's rows in the flattened TND buffer (the Ascend
    ``actual_seq_lengths_query`` convention, which SGLang's attention metadata
    already carries), so request b owns rows ``[ends[b-1], ends[b])``. It used
    to be the raw per-request lengths, which forced a device-side
    ``cat``/``cumsum``/cast before every launch and a ``diff`` in the caller.

    ``current_block_table`` is the page table of the **current bank** (the
    window sub-pool table under hybrid SWA). It defaults to ``block_table``,
    which is only correct when both banks share one page-id space; a current
    layer kept in the window sub-pool must pass its own table, otherwise the
    full-length table's page ids are applied to the smaller pool.

    ``impl`` (keyword-only, default ``"auto"``) selects ``cce`` on arch35
    (3510); ``torch_native`` is available there as the accuracy reference.
    Other architectures are unsupported. An unavailable implementation
    raises instead of falling back.

    Trailing rows past ``actual_seq_qlen[-1]`` are DP/graph padding: every
    impl computes them with clamped reads and masks their outputs to
    out=0 / softmax_max=-inf / softmax_sum=0, so padded buffers are legal
    inputs and no garbage reaches downstream collectives. Callers may also
    slice the padding away before or after the call.

    ``return_stats=False`` returns ``out`` only (the same ``out``, bit for
    bit) and skips the softmax max/sum; a caller that merges nothing downstream
    (the fused path replaced the LSE merge) pays nothing for them.

    ``enable_split_k`` (default ``False``) chooses how the decode kernel walks
    its candidate tiles: ``True`` splits each token's bank-1 tiles across
    several jobs (split-K, merged by one extra vector kernel), ``False`` runs
    the original single-pass form. Both forms are compiled into the fp8 and
    bf16 variants, so the switch only changes the launch; the split form's
    output differs from the single pass only by fp32 summation order.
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
    if not (isinstance(scale, (int, float)) and math.isfinite(scale) and scale > 0):
        raise ValueError("scale must be a positive finite number")
    # A [T, K] row is the same buffer as [T, 1, K]: only re-view when needed.
    topk = topk_indices if topk_indices.dim() == 3 else topk_indices.unsqueeze(1)
    window = (
        window_indices if window_indices.dim() == 3 else window_indices.unsqueeze(1)
    )
    result = get_impl_by_name(_OP, impl)(
        query,
        query_rope,
        prefix_kv,
        prefix_kr,
        current_kv,
        current_kr,
        topk,
        window,
        block_table,
        actual_seq_qlen,
        actual_seq_lengths_kv,
        float(scale),
        current_block_table=current_block_table,
        return_stats=return_stats,
        enable_split_k=enable_split_k,
    )
    if not return_stats:
        return result
    out, m, s = result
    return (
        out,
        m.unsqueeze(0) if m.dim() == 2 else m,
        s.unsqueeze(0) if s.dim() == 2 else s,
    )
