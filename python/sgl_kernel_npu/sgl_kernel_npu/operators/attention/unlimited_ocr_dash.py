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

_prefill_torch_fn = None
_decode_torch_fn = None
_decode_triton_fn = None
_entmax_torch_fn = None
_entmax_triton_fn = None
_prefill_scores_fn = None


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


def _try_entmax_triton(*, scores, block_w, has_win, rel, has_img, img, W, **kwargs):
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


def dash_prefill_score_geometry(
    *,
    row2req,
    cu_seqlens_q,
    context_lens,
    seq_lens,
    W: int,
    block_size: int,
    local_blocks: int,
):
    """Per-row ``(req, keep)`` geometry for the torch prefill score path."""
    from ...implementation.torch_native.attention.unlimited_ocr_dash_route import (
        dash_prefill_score_geometry as impl,
    )

    return impl(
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
    kwargs.pop("real_topk", None)
    return _get_decode_torch_fn()(**kwargs)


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
    kwargs.pop("real_topk", None)
    return _get_decode_torch_fn()(**kwargs)


@register_impl(_ENTMAX, "auto")
def _entmax_auto(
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
    if _try_entmax_triton(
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
        return None
    return _get_entmax_torch_fn()(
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
            "Unlimited-OCR-2 DASH NPU entmax only supports the full-width "
            "window-free route"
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
    """DASH block-sparse prefill attention; auto selects torch_native."""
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
    """DASH block-sparse decode attention; auto prefers Triton."""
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
    """Route candidates with 1.5-entmax; auto prefers the NPU Triton tail."""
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
    """Compute prefill routing scores as one matmul per request."""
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
