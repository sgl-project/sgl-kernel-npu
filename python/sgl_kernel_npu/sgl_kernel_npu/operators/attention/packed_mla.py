"""Ascend 950 MLA operators sharing BF16 pages of 512 latent and 64 RoPE values."""

import torch

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_ARCH = {Generation.ARCH35}
_KV = "attention.packed_kv_rmsnorm_rope_cache"
_PROLOG = "attention.packed_mla_prolog"
_DECODE = "attention.packed_mla_decode"


@register_impl(_KV, "auto", supported_generations=_ARCH)
@register_impl(_KV, "ascendc", supported_generations=_ARCH)
def _kv(*args):
    return torch.ops.npu.sgl_packed_kv_rmsnorm_rope_cache(*args)


@register_operator(_KV)
def packed_kv_rmsnorm_rope_cache(
    kv, gamma, cos, sin, index, cache, epsilon=1e-5, is_output_kv=False, *, impl="auto"
):
    """Normalize and rotate [B,1,S,576], then update cache in place by flat slot.

    Returns the cache alias and optional dense RoPE and latent tensors.
    """
    return get_impl_by_name(_KV, impl)(
        kv, gamma, cos, sin, index, cache, epsilon, is_output_kv
    )


@register_impl(_PROLOG, "auto", supported_generations=_ARCH)
@register_impl(_PROLOG, "ascendc", supported_generations=_ARCH)
def _prolog(*args, **kwargs):
    return torch.ops.npu.sgl_packed_mla_prolog(*args, **kwargs)


@register_operator(_PROLOG)
def packed_mla_prolog(
    token_x,
    weight_dq,
    weight_uq_qr,
    weight_uk,
    weight_dkv_kr,
    rmsnorm_gamma_cq,
    rmsnorm_gamma_ckv,
    rope_sin,
    rope_cos,
    kv_cache,
    cache_index,
    dequant_scale_x=None,
    dequant_scale_w_dq=None,
    dequant_scale_w_uq_qr=None,
    dequant_scale_w_dkv_kr=None,
    *,
    rmsnorm_epsilon_cq=1e-5,
    rmsnorm_epsilon_ckv=1e-5,
    qc_qr_scale=1.0,
    kc_scale=1.0,
    impl="auto",
):
    """Project Q and KV and scatter BF16 latent and RoPE into one cache.

    The projection mode follows token_x and weight_uq_qr. The NZ weights
    weight_dq and weight_dkv_kr must match token_x. For T tokens, hidden
    width H, query rank R and projected width W = heads * (D + 64):

    * BF16/BF16 takes no scales.
    * BF16/INT8 takes only dequant_scale_w_uq_qr, FP32 [1,W].
    * INT8/INT8 takes FP32 scales [T,1], [1,R], [1,W], [1,576] in argument order.
    * MXFP8/MXFP8 takes E8M0 scales [T,H/32], [R,H/32], [W,R/32], [576,H/32].

    Returns BF16 query and query_rope, query_norm in weight_uq_qr dtype,
    and a norm scale. The scale is None for BF16/BF16, FP32 [T,1] for
    INT8 projections, or E8M0 [T,R/32] for MXFP8.
    """
    return get_impl_by_name(_PROLOG, impl)(
        token_x,
        weight_dq,
        weight_uq_qr,
        weight_uk,
        weight_dkv_kr,
        rmsnorm_gamma_cq,
        rmsnorm_gamma_ckv,
        rope_sin,
        rope_cos,
        kv_cache,
        cache_index,
        dequant_scale_x,
        dequant_scale_w_dq,
        dequant_scale_w_uq_qr,
        dequant_scale_w_dkv_kr,
        rmsnorm_epsilon_cq=rmsnorm_epsilon_cq,
        rmsnorm_epsilon_ckv=rmsnorm_epsilon_ckv,
        qc_qr_scale=qc_qr_scale,
        kc_scale=kc_scale,
    )


@register_impl(_DECODE, "auto", supported_generations=_ARCH)
@register_impl(_DECODE, "ascendc", supported_generations=_ARCH)
def _decode(*args):
    return torch.ops.npu.sgl_packed_mla_decode(*args)


@register_operator(_DECODE)
def packed_mla_decode(
    query, query_rope, kv_cache, block_table, seq_lens, scale_value, *, impl="auto"
):
    """Attend to packed pages and return [B,1,H,512] BF16.

    Supply one positive host length per request. Each active INT32 block table
    entry must index a physical page of 128 rows in kv_cache.
    """
    return get_impl_by_name(_DECODE, impl)(
        query, query_rope, kv_cache, block_table, seq_lens, scale_value
    )
