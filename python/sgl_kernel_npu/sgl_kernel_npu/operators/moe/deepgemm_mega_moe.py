# SPDX-License-Identifier: Apache-2.0
"""DeepGEMM MegaMoE with caller-owned weights, workspace and output."""

from functools import cache
from inspect import signature
from typing import NamedTuple

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_ARCH35 = {Generation.ARCH35}
_CAPABILITIES = "moe.get_deepgemm_mega_moe_capabilities"
_ALLOCATE = "moe.get_deepgemm_mega_moe_buffer"
_PACK = "moe.transform_weights_for_mega_moe"
_RUN = "moe.deepgemm_mega_moe"


@cache
def _backend():
    import deep_gemm

    return deep_gemm


class _MegaMoECapabilities(NamedTuple):
    num_cores: int
    supports_num_ai_cores: bool
    supports_post_scale: bool


@register_impl(_CAPABILITIES, "auto", supported_generations=_ARCH35)
@register_impl(_CAPABILITIES, "deep_gemm", supported_generations=_ARCH35)
@cache
def _capabilities():
    backend = _backend()
    params = signature(backend.fp8_fp4_mega_moe).parameters
    return _MegaMoECapabilities(
        backend.get_num_sms(),
        "num_ai_cores" in params,
        "shared_routed_post_scale" in params,
    )


@register_operator(_CAPABILITIES)
def get_deepgemm_mega_moe_capabilities(*, impl="auto"):
    """Query the active device and installed MegaMoE API after device selection.

    impl (str) defaults to "auto", which selects "deep_gemm" on arch35.
    Returns the AI core count (int) and support flags (bool) for an explicit
    core count and routed post-scaling. Cached for one device per process.
    """
    return get_impl_by_name(_CAPABILITIES, impl)()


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

    group is the HCCL ProcessGroup. All ranks must agree on the integer
    dimensions: num_experts (global), num_max_tokens_per_rank (capacity),
    num_topk (routes per row), hidden (H), intermediate_hidden (I) and
    num_shared_experts (0, 1 or 2). An optional live SymmBuffer base supplies
    storage. impl (str) defaults to "auto" (deep_gemm on arch35).
    Returns a SymmBuffer owned by the caller.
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

    l1_weights (gate/up) and l2_weights (down) are contiguous NPU tensor
    pairs. Routed FP4 weights use int8 [L,2I,H/2] and [L,H,I/2]. Shared
    E4M3 weights use [2I,H] and [H,I]. Each int16 scale pair covers 64
    input channels. impl (str) defaults to "auto" (deep_gemm on arch35).
    Returns both transformed (weight, scale) pairs in the same order.
    """
    return get_impl_by_name(_PACK, impl)(l1_weights, l2_weights)


@register_impl(_RUN, "auto", supported_generations=_ARCH35)
@register_impl(_RUN, "deep_gemm", supported_generations=_ARCH35)
def _run(*args, **kwargs):
    return _backend().fp8_fp4_mega_moe(*args, **kwargs)


@register_operator(_RUN)
def deepgemm_mega_moe(
    y,
    l1_weights,
    l2_weights,
    sym_buffer,
    *,
    shared_routed_post_scale=None,
    num_ai_cores=None,
    impl="auto",
    **kwargs,
):
    """Dispatch staged routes, execute experts and combine into y [T,H].

    y is a contiguous BF16 or FP32 NPU tensor. l1_weights and l2_weights
    are the packed gate/up and down pairs from transform_weights_for_mega_moe.
    sym_buffer is a live SymmBuffer with staged activations and routes.
    shared_routed_post_scale (float) selects Combine scaling. num_ai_cores
    (int) overrides the launch grid. None omits either backend option.
    impl (str) defaults to "auto" (deep_gemm on arch35). Optional kwargs
    include shared_l1_weights and shared_l2_weights (packed pairs) and
    low_latency (bool). Returns None.
    """
    if shared_routed_post_scale is not None:
        if sym_buffer.num_topk == 32:
            raise ValueError("shared_routed_post_scale requires num_topk < 32")
        kwargs["shared_routed_post_scale"] = shared_routed_post_scale
    if num_ai_cores is not None:
        kwargs["num_ai_cores"] = num_ai_cores
    return get_impl_by_name(_RUN, impl)(y, l1_weights, l2_weights, sym_buffer, **kwargs)
