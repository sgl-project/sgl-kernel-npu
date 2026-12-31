"""Public Unlimited-OCR-2 DASH operators for Ascend.

The Triton kernels and their torch fallbacks live under
``implementation/triton`` and ``implementation/torch_native``; this module
exposes the operator-registry entry points consumed by SGLang.
"""

from __future__ import annotations

from ..utils.registry import get_impl_by_name, register_impl, register_operator

_PREFILL = "attention.unlimited_ocr_dash_prefill"
_DECODE = "attention.unlimited_ocr_dash_decode"
_ENTMAX = "attention.unlimited_ocr_dash_route_entmax"
_PREFILL_SCORES = "attention.unlimited_ocr_dash_prefill_scores"
_PREFILL_GEOMETRY = "attention.unlimited_ocr_dash_prefill_score_geometry"

_prefill_torch_fn = None
_decode_torch_fn = None
_decode_triton_fn = None
_entmax_torch_fn = None
_entmax_triton_fn = None
_prefill_scores_fn = None
_prefill_geometry_fn = None


def _get_prefill_torch_fn():
    global _prefill_torch_fn
    if _prefill_torch_fn is None:
        from ...implementation.torch_native.attention.unlimited_ocr_dash_attn import (
            dash_sparse_attn_prefill,
        )

        _prefill_torch_fn = dash_sparse_attn_prefill
    return _prefill_torch_fn


def _get_decode_torch_fn():
    global _decode_torch_fn
    if _decode_torch_fn is None:
        from ...implementation.torch_native.attention.unlimited_ocr_dash_attn import (
            dash_sparse_attn_decode,
        )

        _decode_torch_fn = dash_sparse_attn_decode
    return _decode_torch_fn


def _get_decode_triton_fn():
    global _decode_triton_fn
    if _decode_triton_fn is None:
        from ...implementation.triton.attention.unlimited_ocr_dash_decode import (
            dash_sparse_attn_decode_npu,
        )

        _decode_triton_fn = dash_sparse_attn_decode_npu
    return _decode_triton_fn


def _try_decode_triton(**kwargs) -> bool:
    return _get_decode_triton_fn()(**kwargs)


def _get_entmax_torch_fn():
    global _entmax_torch_fn
    if _entmax_torch_fn is None:
        from ...implementation.torch_native.attention.unlimited_ocr_dash_route import (
            dash_route_entmax,
        )

        _entmax_torch_fn = dash_route_entmax
    return _entmax_torch_fn


def _get_entmax_triton_fn():
    global _entmax_triton_fn
    if _entmax_triton_fn is None:
        from ...implementation.triton.attention.unlimited_ocr_dash_route import (
            launch_entmax_npu,
        )

        _entmax_triton_fn = launch_entmax_npu
    return _entmax_triton_fn


def _try_entmax_triton(
    *, scores, block_w, has_win, rel, has_img, img, W, base=None, **kwargs
):
    if has_win or rel:
        return False
    n = min(int(block_w), int(scores.shape[1]))
    if n > W or n > scores.shape[1]:
        return False
    if has_img and (img is None or img.shape[1] < n):
        return False
    return _get_entmax_triton_fn()(
        scores=scores,
        img=img,
        has_img=has_img,
        W=W,
        block_w=block_w,
        **kwargs,
    )


def _get_prefill_scores_fn():
    global _prefill_scores_fn
    if _prefill_scores_fn is None:
        from ...implementation.torch_native.attention.unlimited_ocr_dash_route import (
            dash_prefill_scores,
        )

        _prefill_scores_fn = dash_prefill_scores
    return _prefill_scores_fn


def _get_prefill_geometry_fn():
    global _prefill_geometry_fn
    if _prefill_geometry_fn is None:
        from ...implementation.torch_native.attention.unlimited_ocr_dash_route import (
            dash_prefill_score_geometry,
        )

        _prefill_geometry_fn = dash_prefill_score_geometry
    return _prefill_geometry_fn


@register_impl(_PREFILL_GEOMETRY, "auto")
@register_impl(_PREFILL_GEOMETRY, "torch_native")
def _prefill_geometry_torch(**kwargs):
    return _get_prefill_geometry_fn()(**kwargs)


@register_operator(_PREFILL_GEOMETRY)
def dash_prefill_score_geometry(
    *,
    row2req,
    cu_seqlens_q,
    context_lens,
    seq_lens,
    W: int,
    block_size: int,
    local_blocks: int,
    impl: str = "auto",
):
    """Per-row ``(req, keep)`` geometry for the NPU torch prefill score path.

    Returns ``req`` (per-row request index) and ``keep`` (causal-remote and
    live-length block mask). The geometry depends only on batch metadata, so
    callers can compute it once per prefill step and reuse it for every DASH
    layer and score chunk. ``auto`` aliases ``torch_native``.

    Args:
        row2req: ``[total_q]`` INT32/INT64 request index per query row.
        cu_seqlens_q: ``[num_requests + 1]`` INT32/INT64 cumulative query
            lengths.
        context_lens: ``[num_requests]`` INT32/INT64 prefix lengths.
        seq_lens: ``[num_requests]`` INT32/INT64 live KV lengths.
        W: Logical block width.
        block_size: Tokens per sparse block.
        local_blocks: Number of local window blocks.
        impl: Keyword-only ``"auto"`` or ``"torch_native"``; ``auto`` aliases
            ``torch_native``.
    """
    return get_impl_by_name(_PREFILL_GEOMETRY, impl)(
        row2req=row2req,
        cu_seqlens_q=cu_seqlens_q,
        context_lens=context_lens,
        seq_lens=seq_lens,
        W=W,
        block_size=block_size,
        local_blocks=local_blocks,
    )


@register_impl(_PREFILL, "auto")
@register_impl(_PREFILL, "torch_native")
def _prefill_torch(**kwargs):
    return _get_prefill_torch_fn()(**kwargs)


@register_impl(_DECODE, "auto")
def _decode_auto(**kwargs):
    if _try_decode_triton(**kwargs):
        return None
    return _decode_torch(**kwargs)


@register_impl(_DECODE, "triton")
def _decode_triton(**kwargs):
    if not _try_decode_triton(**kwargs):
        raise ValueError(
            "Unlimited-OCR-2 DASH NPU decode supports dql == 1, MHA with "
            "power-of-two head_dim in [32, 256], block size 32, and shared "
            "router rows"
        )
    return None


@register_impl(_DECODE, "torch_native")
def _decode_torch(**kwargs):
    return _get_decode_torch_fn()(**kwargs)


@register_impl(_ENTMAX, "auto")
def _entmax_auto(**kwargs):
    if _try_entmax_triton(**kwargs):
        return None
    return _entmax_torch(**kwargs)


@register_impl(_ENTMAX, "triton")
def _entmax_triton(
    *,
    rows,
    scores,
    img,
    has_img,
    base,
    out_idx,
    out_bias,
    W,
    idx_scale,
    prior_floor,
    sigma,
    budget,
    M,
    block_w,
    has_win,
    rel,
):
    if not _try_entmax_triton(
        rows=rows,
        scores=scores,
        img=img,
        has_img=has_img,
        out_idx=out_idx,
        out_bias=out_bias,
        W=W,
        idx_scale=idx_scale,
        prior_floor=prior_floor,
        sigma=sigma,
        budget=budget,
        M=M,
        block_w=block_w,
        has_win=has_win,
        rel=rel,
    ):
        raise ValueError(
            "Unlimited-OCR-2 DASH triton entmax requires has_win=False, "
            "rel=False, n = min(block_w, scores.shape[1]) <= W, "
            "1 <= M <= n with M a power of two no larger than 64, "
            "next_power_of_2(n) <= 4096, unit last-dim input strides, and "
            "output buffers with shape [>=rows, >=M]"
        )
    return None


@register_impl(_ENTMAX, "torch_native")
def _entmax_torch(**kwargs):
    return _get_entmax_torch_fn()(**kwargs)


@register_impl(_PREFILL_SCORES, "auto")
@register_impl(_PREFILL_SCORES, "torch_native")
def _prefill_scores_torch(**kwargs):
    return _get_prefill_scores_fn()(**kwargs)


@register_operator(_PREFILL)
def dash_sparse_attn_prefill(
    q,
    k_cache,
    v_cache,
    topk_idx,
    blk_bias,
    block_table,
    cu_seqlens_q,
    seq_lens,
    prefix_lens,
    max_query_len: int,
    num_kv_heads: int,
    sm_scale: float,
    output,
    local_blocks: int = 0,
    sparse_block_size: int = 32,
    cu_seqlens_q_host: list[int] | None = None,
    prefix_lens_host: list[int] | None = None,
    *,
    impl: str = "auto",
) -> None:
    """DASH block-sparse prefill attention over paged KV.

    Each query attends to the remote logical blocks in ``topk_idx`` (with
    optional per-slot ``blk_bias``) and to its local window blocks without
    bias. ``auto`` selects ``torch_native``. A query row with no visible key
    is written as zeros.

    Args:
        q: ``[total_q, num_heads, head_dim]`` FP16/BF16 query (MHA).
        k_cache: ``[num_pages, sparse_block_size, num_kv_heads, head_dim]``
            FP16/BF16 paged keys matching ``q.dtype``.
        v_cache: Paged values with the same shape/dtype as ``k_cache``.
        topk_idx: ``[num_kv_heads, total_q, topk]`` INT32 logical blocks with
            ``-1`` padding; the NPU path reads the shared head row.
        blk_bias: Optional ``[num_kv_heads, total_q, topk]`` FP32 additive
            log-prior bias for remote slots.
        block_table: ``[num_requests, max_blocks]`` INT32/INT64 logical-to-
            physical page table.
        cu_seqlens_q: ``[num_requests + 1]`` INT32/INT64 cumulative query
            lengths.
        seq_lens: ``[num_requests]`` INT32/INT64 live KV lengths.
        prefix_lens: ``[num_requests]`` INT32/INT64 prefix lengths.
        max_query_len: Upper bound of the per-request query length. Accepted
            for SGLang interface parity; the NPU ``torch_native`` implementation
            derives query ranges from ``cu_seqlens_q``/``prefix_lens`` and does
            not use it.
        num_kv_heads: KV head count; must equal ``num_heads``.
        sm_scale: Softmax scale.
        output: ``[total_q, num_heads, head_dim]`` destination written in
            place, same dtype as ``q``.
        local_blocks: Number of local window blocks.
        sparse_block_size: Tokens per KV page / sparse block.
        cu_seqlens_q_host: Optional cumulative query lengths on the host.
        prefix_lens_host: Optional prefix lengths on the host.
        impl: Keyword-only ``"auto"`` or ``"torch_native"``; ``auto`` aliases
            ``torch_native``.
    """
    return get_impl_by_name(_PREFILL, impl)(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        topk_idx=topk_idx,
        blk_bias=blk_bias,
        block_table=block_table,
        cu_seqlens_q=cu_seqlens_q,
        seq_lens=seq_lens,
        prefix_lens=prefix_lens,
        max_query_len=max_query_len,
        num_kv_heads=num_kv_heads,
        sm_scale=sm_scale,
        output=output,
        local_blocks=local_blocks,
        sparse_block_size=sparse_block_size,
        cu_seqlens_q_host=cu_seqlens_q_host,
        prefix_lens_host=prefix_lens_host,
    )


@register_operator(_DECODE)
def dash_sparse_attn_decode(
    q,
    k_cache,
    v_cache,
    topk_idx,
    blk_bias,
    block_table,
    seq_lens,
    num_kv_heads: int,
    sm_scale: float,
    output,
    decode_query_len: int,
    local_blocks: int = 0,
    sparse_block_size: int = 32,
    real_topk: int | None = None,
    *,
    impl: str = "auto",
) -> None:
    """DASH block-sparse decode attention over paged KV.

    Processes one query token per request (``decode_query_len == 1``). ``auto``
    uses the NPU Triton kernel when the shape is supported and otherwise falls
    back to ``torch_native``; requesting ``impl="triton"`` rejects unsupported
    shapes.

    Args:
        q: ``[total_q, num_heads, head_dim]`` FP16/BF16 query.
        k_cache: ``[num_pages, sparse_block_size, num_kv_heads, head_dim]``
            FP16/BF16 paged keys matching ``q.dtype``.
        v_cache: Paged values with the same shape/dtype as ``k_cache``.
        topk_idx: ``[num_kv_heads, total_q, topk]`` INT32 logical blocks with
            ``-1`` padding. Triton requires shared rows (``stride(0) == 0``).
        blk_bias: Optional ``[num_kv_heads, total_q, topk]`` FP32 additive
            log-prior bias for remote slots.
        block_table: ``[num_requests, max_blocks]`` INT32/INT64 logical-to-
            physical page table.
        seq_lens: ``[num_requests]`` INT32/INT64 live KV lengths.
        num_kv_heads: KV head count.
        sm_scale: Softmax scale.
        output: ``[total_q, num_heads, head_dim]`` destination written in
            place, same dtype as ``q``.
        decode_query_len: Query tokens per request; only ``1`` is supported.
        local_blocks: Number of local window blocks.
        sparse_block_size: Tokens per KV page / sparse block.
        real_topk: Optional number of active router slots; slots at index
            ``>= real_topk`` are ignored by all implementations. Triton requires
            the resulting active slot count to be in ``[1, 64]``. None uses all
            slots. Defaults to None.
        impl: Keyword-only ``"auto"``, ``"triton"`` or ``"torch_native"``;
            ``auto`` prefers Triton and falls back to ``torch_native``.
    """
    return get_impl_by_name(_DECODE, impl)(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        topk_idx=topk_idx,
        blk_bias=blk_bias,
        block_table=block_table,
        seq_lens=seq_lens,
        num_kv_heads=num_kv_heads,
        sm_scale=sm_scale,
        output=output,
        decode_query_len=decode_query_len,
        local_blocks=local_blocks,
        sparse_block_size=sparse_block_size,
        real_topk=real_topk,
    )


@register_operator(_ENTMAX)
def dash_route_entmax(
    *,
    rows: int,
    scores,
    img,
    has_img: bool,
    base,
    out_idx,
    out_bias,
    W: int,
    idx_scale: float,
    prior_floor: float,
    sigma: float,
    budget: int,
    M: int,
    block_w: int,
    has_win: bool,
    rel: bool,
    impl: str = "auto",
) -> None:
    """Select DASH blocks with 1.5-entmax and write indices and biases.

    The operator follows the official HF inference / vLLM router order: select
    the top-M candidate scores, solve 1.5-entmax over those M values, then keep
    the hard top-k selection. The training forward instead solves 1.5-entmax over
    all candidate blocks before applying top-k.

    ``auto`` uses the NPU Triton tail for the window-free, non-relative route
    when ``M`` is a power of two no larger than 64,
    ``1 <= M <= min(block_w, scores.shape[1])``,
    ``min(block_w, scores.shape[1]) <= W``,
    ``next_power_of_2(min(block_w, scores.shape[1])) <= 4096``, and the last-dim
    strides of ``scores``, ``out_idx``, ``out_bias`` (and ``img`` when
    ``has_img``) are 1; otherwise it uses ``torch_native``. Requesting
    ``impl="triton"`` raises when any of those constraints is not met. Outputs
    are written in place with ``-1`` / ``0`` padding in every unused slot,
    including columns beyond ``M`` up to the output buffer width.

    Args:
        rows: Number of query rows to process.
        scores: ``[>=rows, width]`` FP32 candidate block scores.
        img: ``[>=rows, width]`` bool/INT8 image candidate mask, or ``None``
            when ``has_img`` is false.
        has_img: Whether ``img`` masks candidates; an empty image mask falls
            back to all remote candidates per row.
        base: ``[>=rows]`` INT32/INT64 base column per row for windowed mode
            (unused when ``has_win`` is false).
        out_idx: ``[>=rows, >=M]`` INT32 destination written in place; every
            unused entry (including columns ``>= M``) is set to ``-1``.
        out_bias: ``[>=rows, >=M]`` FP32 destination written in place; every
            unused entry (including columns ``>= M``) is set to ``0``.
        W: Logical block width.
        idx_scale: Scale applied to candidate scores before selection and entmax.
        prior_floor: Lower bound for the entmax prior in the log.
        sigma: Positive denominator for the centered log-prior bias.
        budget: Hard top-k budget applied to the top-M candidates (clamped by
            ``M`` and the row width).
        M: Number of top-M entmax candidates and output slots (integer >= 1;
            Triton requires a power of two no larger than 64 and
            ``1 <= M <= min(block_w, scores.shape[1])``).
        block_w: Row width used by the Triton kernel, usually
            ``next_power_of_2(W)``.
        has_win: Windowed score mode (``torch_native`` only).
        rel: Relative score columns (``torch_native`` only).
        impl: Keyword-only ``"auto"``, ``"triton"`` or ``"torch_native"``;
            ``auto`` prefers Triton and falls back to ``torch_native``.
    """
    return get_impl_by_name(_ENTMAX, impl)(
        rows=rows,
        scores=scores,
        img=img,
        has_img=has_img,
        base=base,
        out_idx=out_idx,
        out_bias=out_bias,
        W=W,
        idx_scale=idx_scale,
        prior_floor=prior_floor,
        sigma=sigma,
        budget=budget,
        M=M,
        block_w=block_w,
        has_win=has_win,
        rel=rel,
    )


@register_operator(_PREFILL_SCORES)
def dash_prefill_scores(
    *,
    idx_q,
    k_bar,
    block_table,
    req,
    keep,
    out,
    off: int,
    n: int,
    W: int,
    inv_sqrt_d: float,
    cu_seqlens_q_host: list[int],
    context_lens_host: list[int] | None = None,
    seq_lens_host: list[int] | None = None,
    block_size: int,
    local_blocks: int,
    impl: str = "auto",
) -> None:
    """Compute DASH prefill block scores into a caller-owned buffer.

    For query rows ``[off, off + n)``, computes the query/page-summary dot
    products per request, scales by ``inv_sqrt_d``, clamps the scores and
    writes them into ``out``; columns not enabled by ``keep`` are set to
    ``SCORE_NEG``. ``auto`` selects ``torch_native``.

    Args:
        idx_q: ``[total_q, D]`` FP16/BF16 query index vectors.
        k_bar: ``[num_pages, D]`` FP32 page summaries.
        block_table: ``[num_requests, max_blocks]`` INT32/INT64 page table.
        req: ``[total_q]`` INT32/INT64 request index per query row. Accepted for
            SGLang interface parity; the NPU ``torch_native`` implementation
            segments rows from ``cu_seqlens_q_host`` and does not use it.
        keep: ``[total_q, W]`` bool mask of causal-remote live blocks.
        out: ``[n, W]`` FP32 destination written in place.
        off: First query row of this chunk.
        n: Number of query rows in this chunk.
        W: Logical block width.
        inv_sqrt_d: Score scale.
        cu_seqlens_q_host: Cumulative query lengths on the host.
        context_lens_host: Optional prefix lengths on the host.
        seq_lens_host: Optional live KV lengths on the host.
        block_size: Tokens per sparse block.
        local_blocks: Number of local window blocks.
        impl: Keyword-only ``"auto"`` or ``"torch_native"``; ``auto`` aliases
            ``torch_native``.
    """
    return get_impl_by_name(_PREFILL_SCORES, impl)(
        idx_q=idx_q,
        k_bar=k_bar,
        block_table=block_table,
        req=req,
        keep=keep,
        out=out,
        off=off,
        n=n,
        W=W,
        inv_sqrt_d=inv_sqrt_d,
        cu_seqlens_q_host=cu_seqlens_q_host,
        context_lens_host=context_lens_host,
        seq_lens_host=seq_lens_host,
        block_size=block_size,
        local_blocks=local_blocks,
    )
