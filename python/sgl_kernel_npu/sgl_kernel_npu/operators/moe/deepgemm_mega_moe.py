# SPDX-License-Identifier: Apache-2.0
"""DeepGEMM MegaMoE with caller-owned weights, workspace and output."""

from functools import cache

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_ARCH35 = {Generation.ARCH35}
_ALLOCATE = "moe.get_deepgemm_mega_moe_buffer"
_PACK = "moe.transform_weights_for_mega_moe"
_RUN = "moe.deepgemm_mega_moe"


@cache
def _backend():
    import deep_gemm

    return deep_gemm


@register_impl(_ALLOCATE, "auto", supported_generations=_ARCH35)
@register_impl(_ALLOCATE, "deep_gemm", supported_generations=_ARCH35)
def _allocate(*args, **kwargs):
    return _backend().SymmBuffer(*args, **kwargs)


@register_operator(_ALLOCATE)
def get_deepgemm_mega_moe_buffer(
    group,
    num_experts,
    num_max_tokens_per_rank,
    num_topk,
    hidden,
    intermediate_hidden,
    *,
    num_shared_experts=0,
    base=None,
    impl="auto",
):
    """Allocate a DeepGEMM symmetric buffer collectively before graph capture.

    All ranks in the HCCL group must agree on the integer dimensions and
    shared expert count. Pass a live base buffer to reuse its storage.
    """
    if not 1 <= num_topk <= 32:
        raise ValueError("num_topk must be in [1, 32]")
    if num_shared_experts not in (0, 1, 2):
        raise ValueError("num_shared_experts must be 0, 1 or 2")
    if (
        hidden <= 0
        or hidden % 512
        or intermediate_hidden < 512
        or intermediate_hidden % 256
    ):
        raise ValueError(
            "hidden must be a positive multiple of 512 and intermediate_hidden a multiple of 256 >= 512"
        )
    return get_impl_by_name(_ALLOCATE, impl)(
        group,
        num_experts,
        num_max_tokens_per_rank,
        num_topk,
        hidden,
        intermediate_hidden,
        num_shared_experts=num_shared_experts,
        base=base,
    )


@register_impl(_PACK, "auto", supported_generations=_ARCH35)
@register_impl(_PACK, "deep_gemm", supported_generations=_ARCH35)
def _pack(l1_weights, l2_weights):
    return _backend().transform_weights_for_mega_moe(l1_weights, l2_weights)


@register_operator(_PACK)
def transform_weights_for_mega_moe(l1_weights, l2_weights, *, impl="auto"):
    """Pack (weight, scale) pairs for DeepGEMM before buffer allocation.

    Logical projections [2I,H] and [H,I] have a leading local expert axis
    for packed FP4 routed weights. Shared weights use FP8. Return two pairs.
    """
    return get_impl_by_name(_PACK, impl)(l1_weights, l2_weights)


@register_impl(_RUN, "auto", supported_generations=_ARCH35)
@register_impl(_RUN, "deep_gemm", supported_generations=_ARCH35)
def _run(*args, **kwargs):
    return _backend().fp8_fp4_mega_moe(*args, **kwargs)


@register_operator(_RUN)
def deepgemm_mega_moe(y, l1_weights, l2_weights, sym_buffer, *, impl="auto", **kwargs):
    """Dispatch staged routes, execute experts and combine into y [T,H].

    auto uses DeepGEMM on arch35. Pass packed routed pairs and a live
    DeepGEMM buffer. Forward optional shared weights, low_latency,
    shared_routed_post_scale and num_ai_cores unchanged. Returns None.
    """
    if kwargs.get("shared_routed_post_scale") is not None and sym_buffer.num_topk == 32:
        raise ValueError("shared_routed_post_scale requires num_topk < 32")
    return get_impl_by_name(_RUN, impl)(y, l1_weights, l2_weights, sym_buffer, **kwargs)
