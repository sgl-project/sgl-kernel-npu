# SPDX-License-Identifier: Apache-2.0
"""Public Ascend 950 (arch35) TileLang Muse Glimmer & DFlash speculative operators."""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from ..utils.generation import Generation, get_hardware
from ..utils.registry import get_impl_by_name, register_impl, register_operator
from ..utils.tilelang_utils import tilelang_available

_tl_mod = None
_native_mod = None


def _get_tl():
    global _tl_mod
    if _tl_mod is None:
        from ...implementation.tilelang.speculative import muse_glimmer as tl_mod

        _tl_mod = tl_mod
    return _tl_mod


def _try_get_tl():
    """Lazily verify that the Muse Glimmer TileLang backend can import and run."""
    if not tilelang_available():
        return None
    try:
        mod = _get_tl()
    except Exception:
        return None
    if not mod.is_tilelang_ascend_available():
        return None
    return mod


def _require_tl():
    mod = _get_tl()
    if not mod.is_tilelang_ascend_available():
        raise RuntimeError(
            "TileLang-Ascend Muse Glimmer backend is unavailable "
            "(tilelang failed to import or SGL_NPU_DISABLE_TILELANG=1)."
        )
    return mod


def _get_native():
    global _native_mod
    if _native_mod is None:
        from ...implementation.torch_native.speculative import muse_glimmer as native

        _native_mod = native
    return _native_mod


def is_muse_glimmer_tilelang_available() -> bool:
    """Return True when running on Ascend arch35 with importable TileLang-Ascend."""
    try:
        if get_hardware().generation is not Generation.ARCH35:
            return False
    except Exception:
        return False
    return _try_get_tl() is not None


def _register_muse_op(
    op_suffix: str,
    fn_name: str,
    *,
    arch35_only: bool = False,
    returns_bool: bool = False,
) -> str:
    op_name = f"speculative.muse_glimmer_{op_suffix}"
    native_gens = {Generation.ARCH35} if arch35_only else None

    @register_impl(op_name, "tilelang", supported_generations={Generation.ARCH35})
    def _tl_impl(*args, **kwargs):
        return getattr(_require_tl(), fn_name)(*args, **kwargs)

    @register_impl(op_name, "torch_native", supported_generations=native_gens)
    def _native_impl(*args, **kwargs):
        return getattr(_get_native(), fn_name)(*args, **kwargs)

    @register_impl(op_name, "auto", supported_generations={Generation.ARCH35})
    def _auto_arch35(*args, **kwargs):
        tl_mod = _try_get_tl()
        if tl_mod is not None:
            res = getattr(tl_mod, fn_name)(*args, **kwargs)
            if returns_bool:
                if res:
                    return True
            elif res is not None:
                return res
        return getattr(_get_native(), fn_name)(*args, **kwargs)

    if not arch35_only:

        @register_impl(op_name, "auto", supported_generations={Generation.ARCH22})
        def _auto_arch22(*args, **kwargs):
            return getattr(_get_native(), fn_name)(*args, **kwargs)

    return op_name


_OP_SPLIT_QKV_KVCACHE = _register_muse_op(
    "fused_split_qkv_qknorm_rope_kvcache", "fused_split_qkv_qknorm_rope_kvcache"
)
_OP_SPLIT_QKV = _register_muse_op(
    "fused_split_qkv_qknorm_rope", "fused_split_qkv_qknorm_rope"
)
_OP_SIGMOID_MUL_MX = _register_muse_op(
    "fused_sigmoid_mul_mx_quant", "fused_sigmoid_mul_mx_quant", arch35_only=True
)
_OP_POSTNORM_ADD_PRENORM_MX = _register_muse_op(
    "fused_postnorm_add_prenorm_mxquant",
    "fused_postnorm_add_prenorm_mxquant",
    arch35_only=True,
)
_OP_DFLASH_GROUPED_CONV = _register_muse_op(
    "tilelang_dflash_grouped_conv", "tilelang_dflash_grouped_conv"
)
_OP_SCALE_SOFTCAP_FP32 = _register_muse_op(
    "fused_scale_softcap_to_fp32", "fused_scale_softcap_to_fp32"
)
_OP_BF16_ARGMAX = _register_muse_op("fused_bf16_argmax", "fused_bf16_argmax")
_OP_BF16_TOPK16 = _register_muse_op("fused_bf16_topk16", "fused_bf16_topk16")
_OP_DRAFT_SPLIT_QKV = _register_muse_op(
    "fused_draft_split_qkv_qknorm_rope", "fused_draft_split_qkv_qknorm_rope"
)
_OP_DRAFT_SPLIT_QKV_KVCACHE = _register_muse_op(
    "fused_draft_split_qkv_qknorm_rope_kvcache",
    "fused_draft_split_qkv_qknorm_rope_kvcache",
)
_OP_DFLASH_CONV_FINISH_NORM = _register_muse_op(
    "fused_dflash_conv_finish_add_rmsnorm", "fused_dflash_conv_finish_add_rmsnorm"
)
_OP_DRAFT_KV_STORE = _register_muse_op(
    "fused_draft_kv_knorm_rope_store",
    "fused_draft_kv_knorm_rope_store",
    returns_bool=True,
)
_OP_DRAFT_KV_STORE_ALL_LAYERS = _register_muse_op(
    "fused_draft_kv_knorm_rope_store_all_layers",
    "fused_draft_kv_knorm_rope_store_all_layers",
    returns_bool=True,
)
_OP_DFLASH_SELECTOR_WALK = _register_muse_op(
    "fused_dflash_selector_walk_and_confidence",
    "fused_dflash_selector_walk_and_confidence",
    returns_bool=True,
)
_OP_BF16_SOFTCAP_LSE = _register_muse_op(
    "fused_bf16_softcap_lse", "fused_bf16_softcap_lse"
)
_OP_DFLASH_SPARSE_CHAIN_ACCEPT = _register_muse_op(
    "fused_dflash_sparse_chain_accept", "fused_dflash_sparse_chain_accept"
)


@register_operator(_OP_SPLIT_QKV_KVCACHE)
def fused_split_qkv_qknorm_rope_kvcache(
    qkv: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    kv_loc: torch.Tensor,
    positions: Optional[torch.Tensor] = None,
    cos_sin_cache: Optional[torch.Tensor] = None,
    q_chunks: Optional[int] = None,
    *,
    impl: str = "auto",
) -> Optional[torch.Tensor]:
    """Fused QKV split + weightless QK-RMSNorm + optional NeoX RoPE + paged KV scatter."""
    return get_impl_by_name(_OP_SPLIT_QKV_KVCACHE, impl)(
        qkv,
        num_q_heads,
        num_kv_heads,
        head_dim,
        eps,
        k_cache,
        v_cache,
        kv_loc,
        positions=positions,
        cos_sin_cache=cos_sin_cache,
        q_chunks=q_chunks,
    )


@register_operator(_OP_SPLIT_QKV)
def fused_split_qkv_qknorm_rope(
    qkv: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
    positions: Optional[torch.Tensor] = None,
    cos_sin_cache: Optional[torch.Tensor] = None,
    q_chunks: Optional[int] = None,
    *,
    impl: str = "auto",
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Fused QKV split + weightless QK-RMSNorm + optional NeoX RoPE -> ``(Q, K, V)``."""
    return get_impl_by_name(_OP_SPLIT_QKV, impl)(
        qkv,
        num_q_heads,
        num_kv_heads,
        head_dim,
        eps,
        positions=positions,
        cos_sin_cache=cos_sin_cache,
        q_chunks=q_chunks,
    )


@register_operator(_OP_SIGMOID_MUL_MX)
def fused_sigmoid_mul_mx_quant(
    x: torch.Tensor,
    gate_src: torch.Tensor,
    gate_offset: int = 0,
    *,
    impl: str = "auto",
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Fused ``mx_quant(x * sigmoid(gate_src[:, gate_offset:gate_offset+D]))``."""
    return get_impl_by_name(_OP_SIGMOID_MUL_MX, impl)(
        x, gate_src, gate_offset=gate_offset
    )


@register_operator(_OP_POSTNORM_ADD_PRENORM_MX)
def fused_postnorm_add_prenorm_mxquant(
    delta: torch.Tensor,
    residual: torch.Tensor,
    w_post: torch.Tensor,
    w_pre: torch.Tensor,
    eps_post: float,
    eps_pre: float,
    *,
    impl: str = "auto",
) -> Optional[Tuple[Tuple[torch.Tensor, torch.Tensor], torch.Tensor]]:
    """Fused ``res_new = res + rmsnorm(delta, w_post)`` + ``mx_quant(rmsnorm(res_new, w_pre))``."""
    return get_impl_by_name(_OP_POSTNORM_ADD_PRENORM_MX, impl)(
        delta, residual, w_post, w_pre, eps_post, eps_pre
    )


@register_operator(_OP_DFLASH_GROUPED_CONV)
def tilelang_dflash_grouped_conv(
    hidden_states: torch.Tensor,
    coef_all: torch.Tensor,
    base: torch.Tensor,
    side: int,
    block_size: int,
    group_size: int,
    taps: int,
    *,
    impl: str = "auto",
) -> Optional[torch.Tensor]:
    """2-tap DFlash grouped convolution reading contiguous ``coef_all [R, 4, G]``."""
    return get_impl_by_name(_OP_DFLASH_GROUPED_CONV, impl)(
        hidden_states, coef_all, base, side, block_size, group_size, taps
    )


@register_operator(_OP_SCALE_SOFTCAP_FP32)
def fused_scale_softcap_to_fp32(
    logits: torch.Tensor,
    valid_vocab: int,
    logit_scale: Optional[float],
    softcap: float,
    out: Optional[torch.Tensor] = None,
    *,
    impl: str = "auto",
) -> Optional[torch.Tensor]:
    """Fused BF16-rounded logit scale + FP32 tanh softcap over ``logits[:, :valid_vocab]``."""
    return get_impl_by_name(_OP_SCALE_SOFTCAP_FP32, impl)(
        logits, valid_vocab, logit_scale, softcap, out=out
    )


@register_operator(_OP_BF16_ARGMAX)
def fused_bf16_argmax(
    logits: torch.Tensor,
    valid_vocab: int,
    logit_scale: Optional[float] = None,
    softcap: Optional[float] = None,
    *,
    impl: str = "auto",
) -> Optional[torch.Tensor]:
    """Direct BF16 row argmax preserving BF16 logit scale rounding and optional softcap."""
    return get_impl_by_name(_OP_BF16_ARGMAX, impl)(
        logits, valid_vocab, logit_scale=logit_scale, softcap=softcap
    )


@register_operator(_OP_BF16_TOPK16)
def fused_bf16_topk16(
    logits: torch.Tensor,
    k: int,
    valid_vocab: int,
    *,
    impl: str = "auto",
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Single-pass NaN-safe BF16 exact top-16 over ``logits[:, :valid_vocab]``."""
    return get_impl_by_name(_OP_BF16_TOPK16, impl)(logits, k, valid_vocab)


@register_operator(_OP_DRAFT_SPLIT_QKV)
def fused_draft_split_qkv_qknorm_rope(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
    *,
    impl: str = "auto",
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Fused draft QKV split + weighted QK-RMSNorm + NeoX RoPE -> ``(Q, K, V)``."""
    return get_impl_by_name(_OP_DRAFT_SPLIT_QKV, impl)(
        qkv,
        positions,
        cos_sin_cache,
        q_weight,
        k_weight,
        num_q_heads,
        num_kv_heads,
        head_dim,
        eps,
    )


@register_operator(_OP_DRAFT_SPLIT_QKV_KVCACHE)
def fused_draft_split_qkv_qknorm_rope_kvcache(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    kv_loc: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
    *,
    impl: str = "auto",
) -> Optional[torch.Tensor]:
    """Fused draft QKV split + weighted QK-RMSNorm + NeoX RoPE + direct KV cache scatter."""
    return get_impl_by_name(_OP_DRAFT_SPLIT_QKV_KVCACHE, impl)(
        qkv,
        positions,
        cos_sin_cache,
        q_weight,
        k_weight,
        k_cache,
        v_cache,
        kv_loc,
        num_q_heads,
        num_kv_heads,
        head_dim,
        eps,
    )


@register_operator(_OP_DFLASH_CONV_FINISH_NORM)
def fused_dflash_conv_finish_add_rmsnorm(
    hidden_states: torch.Tensor,
    coef_all: torch.Tensor,
    base: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    block_size: int,
    group_size: int,
    taps: int,
    *,
    impl: str = "auto",
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Fused DFlash grouped-conv finish + residual add + RMSNorm -> ``(norm_out, res_out)``."""
    return get_impl_by_name(_OP_DFLASH_CONV_FINISH_NORM, impl)(
        hidden_states,
        coef_all,
        base,
        residual,
        norm_weight,
        eps,
        block_size,
        group_size,
        taps,
    )


@register_operator(_OP_DRAFT_KV_STORE)
def fused_draft_kv_knorm_rope_store(
    kv_all: torch.Tensor,
    col_offset: int,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    k_weight: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cache_loc: torch.Tensor,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
    commit_lens: Optional[torch.Tensor] = None,
    block_size: int = 0,
    *,
    impl: str = "auto",
) -> bool:
    """Fused draft KV slice + weighted K-RMSNorm + NeoX RoPE + direct KV cache store."""
    return bool(
        get_impl_by_name(_OP_DRAFT_KV_STORE, impl)(
            kv_all,
            col_offset,
            positions,
            cos_sin_cache,
            k_weight,
            k_cache,
            v_cache,
            cache_loc,
            num_kv_heads,
            head_dim,
            eps,
            commit_lens=commit_lens,
            block_size=block_size,
        )
    )


@register_operator(_OP_DRAFT_KV_STORE_ALL_LAYERS)
def fused_draft_kv_knorm_rope_store_all_layers(
    kv_all: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    k_weights_stacked: torch.Tensor,
    k_caches: list[torch.Tensor],
    v_caches: list[torch.Tensor],
    cache_loc: torch.Tensor,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
    commit_lens: Optional[torch.Tensor] = None,
    block_size: int = 0,
    *,
    impl: str = "auto",
) -> bool:
    """Single-launch fused 5-layer draft KV inject (K-RMSNorm + NeoX RoPE + KV Store)."""
    return bool(
        get_impl_by_name(_OP_DRAFT_KV_STORE_ALL_LAYERS, impl)(
            kv_all,
            positions,
            cos_sin_cache,
            k_weights_stacked,
            k_caches,
            v_caches,
            cache_loc,
            num_kv_heads,
            head_dim,
            eps,
            commit_lens=commit_lens,
            block_size=block_size,
        )
    )


@register_operator(_OP_DFLASH_SELECTOR_WALK)
def fused_dflash_selector_walk_and_confidence(
    *,
    predecessor_codebook: torch.Tensor,
    successor_codebook: torch.Tensor,
    hidden_proj: torch.Tensor,
    candidate_ids: torch.Tensor,
    unary_logits: torch.Tensor,
    anchor_token_ids: torch.Tensor,
    uniforms: torch.Tensor,
    temperatures: torch.Tensor,
    greedy_mask: torch.Tensor,
    tokens_out: torch.Tensor,
    candidate_out: torch.Tensor,
    q_out: torch.Tensor,
    slope: Optional[torch.Tensor] = None,
    intercepts: Optional[torch.Tensor] = None,
    features_out: Optional[torch.Tensor] = None,
    confidence_out: Optional[torch.Tensor] = None,
    impl: str = "auto",
) -> bool:
    """On-the-fly single-path CandidateSelector walk + online acceptance prediction."""
    return bool(
        get_impl_by_name(_OP_DFLASH_SELECTOR_WALK, impl)(
            predecessor_codebook=predecessor_codebook,
            successor_codebook=successor_codebook,
            hidden_proj=hidden_proj,
            candidate_ids=candidate_ids,
            unary_logits=unary_logits,
            anchor_token_ids=anchor_token_ids,
            uniforms=uniforms,
            temperatures=temperatures,
            greedy_mask=greedy_mask,
            tokens_out=tokens_out,
            candidate_out=candidate_out,
            q_out=q_out,
            slope=slope,
            intercepts=intercepts,
            features_out=features_out,
            confidence_out=confidence_out,
        )
    )


@register_operator(_OP_BF16_SOFTCAP_LSE)
def fused_bf16_softcap_lse(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    valid_vocab: int,
    logit_scale: Optional[float] = None,
    softcap: Optional[float] = None,
    row_max: Optional[torch.Tensor] = None,
    *,
    impl: str = "auto",
) -> Optional[torch.Tensor]:
    """Single-pass streaming ``logsumexp(softcap(logits * scale) / temp)`` on BF16."""
    return get_impl_by_name(_OP_BF16_SOFTCAP_LSE, impl)(
        logits,
        temperatures,
        valid_vocab,
        logit_scale=logit_scale,
        softcap=softcap,
        row_max=row_max,
    )


@register_operator(_OP_DFLASH_SPARSE_CHAIN_ACCEPT)
def fused_dflash_sparse_chain_accept(
    *,
    topk_vals: torch.Tensor,
    topk_ids: torch.Tensor,
    full_lse: Optional[torch.Tensor],
    candidates: torch.Tensor,
    candidate_ids: torch.Tensor,
    q_rows: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    min_ps: torch.Tensor,
    coins: torch.Tensor,
    coins_final: torch.Tensor,
    starts: torch.Tensor,
    vlens: torch.Tensor,
    compact_mode: bool,
    need_top_p: bool,
    need_min_p: bool,
    logit_scale: Optional[float] = None,
    softcap: Optional[float] = None,
    impl: str = "auto",
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Single-launch fused sparse chain rejection sampling + residual bonus."""
    return get_impl_by_name(_OP_DFLASH_SPARSE_CHAIN_ACCEPT, impl)(
        topk_vals=topk_vals,
        topk_ids=topk_ids,
        full_lse=full_lse,
        candidates=candidates,
        candidate_ids=candidate_ids,
        q_rows=q_rows,
        temperatures=temperatures,
        top_ks=top_ks,
        top_ps=top_ps,
        min_ps=min_ps,
        coins=coins,
        coins_final=coins_final,
        starts=starts,
        vlens=vlens,
        compact_mode=compact_mode,
        need_top_p=need_top_p,
        need_min_p=need_min_p,
        logit_scale=logit_scale,
        softcap=softcap,
    )


__all__ = [
    "fused_bf16_argmax",
    "fused_bf16_softcap_lse",
    "fused_bf16_topk16",
    "fused_dflash_conv_finish_add_rmsnorm",
    "fused_dflash_selector_walk_and_confidence",
    "fused_dflash_sparse_chain_accept",
    "fused_draft_kv_knorm_rope_store",
    "fused_draft_kv_knorm_rope_store_all_layers",
    "fused_draft_split_qkv_qknorm_rope",
    "fused_draft_split_qkv_qknorm_rope_kvcache",
    "fused_postnorm_add_prenorm_mxquant",
    "fused_scale_softcap_to_fp32",
    "fused_sigmoid_mul_mx_quant",
    "fused_split_qkv_qknorm_rope",
    "fused_split_qkv_qknorm_rope_kvcache",
    "is_muse_glimmer_tilelang_available",
    "tilelang_dflash_grouped_conv",
]
