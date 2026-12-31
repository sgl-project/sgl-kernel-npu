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

    Args:
        impl (str): "auto" (default) selects "deep_gemm" on arch35.

    Returns:
        A named tuple with num_cores (int), supports_num_ai_cores (bool)
        and supports_post_scale (bool), cached for one device per process.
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
    """Allocate an EP workspace collectively before graph capture.

    All ranks must agree on the buffer dimensions.

    Args:
        group (torch.distributed.ProcessGroup): Initialized HCCL group.
        num_experts (int): Global routed expert count, evenly split across ranks.
        num_max_tokens_per_rank (int): Maximum number of local token rows.
        num_topk (int): Routed experts per token, from 1 to 32.
        hidden (int): Hidden width H, a positive multiple of 512.
        intermediate_hidden (int): Expert width I, a multiple of 256 and at least 512.
        num_shared_experts (int): Replicated shared experts, 0 (default), 1 or 2.
        base (SymmBuffer | None): Optional live buffer providing storage.
            Use the same group and serialize accesses to the shared storage.
        impl (str): "auto" (default) selects "deep_gemm" on arch35.

    Returns:
        A caller-owned SymmBuffer. Keep it alive through all graph replays.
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
    """Pack contiguous NPU (weight, scale) pairs before EP allocation.

    L is the local routed expert count. H and I are the hidden and expert
    widths. For shared weights, S is the combined shared intermediate width.
    Each int8 holds two E2M1 values and each int16 holds two E8M0 scales.

    Args:
        l1_weights (tuple): Gate/up weights and scales. Routed shapes are
            int8 [L, 2I, H/2] and int16 [L, 2I, H/64]. Shared shapes are
            E4M3 [2S, H] and int16 [2S, H/64].
        l2_weights (tuple): Down weights and scales. Routed shapes are
            int8 [L, H, I/2] and int16 [L, H, I/64]. Shared shapes are
            E4M3 [H, S] and int16 [H, S/64].
        impl (str): "auto" (default) selects "deep_gemm" on arch35.

    Returns:
        Packed gate/up and down (weight, scale) pairs in input order.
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
    """Dispatch staged routes, execute experts and combine into y in place.

    Args:
        y (torch.Tensor): Contiguous BF16 or FP32 NPU output [T, H].
        l1_weights (tuple): Packed routed gate/up pair from transform_weights_for_mega_moe.
        l2_weights (tuple): Packed routed down pair from the same call.
        sym_buffer (SymmBuffer): Live workspace with T rows of activations,
            scales, route IDs and weights staged on this rank.
        shared_routed_post_scale (float | None): Scale the routed sum before
            adding shared output. Requires shared weights and num_topk < 32.
            None (default) omits the option.
        num_ai_cores (int | None): Override the launch grid. None uses the backend default.
        impl (str): "auto" (default) selects "deep_gemm" on arch35.
        **kwargs: Backend options including shared_l1_weights and
            shared_l2_weights (packed shared pairs) and low_latency (bool).

    Returns:
        None. The result is written to y.
    """
    if shared_routed_post_scale is not None:
        if sym_buffer.num_topk == 32:
            raise ValueError("shared_routed_post_scale requires num_topk < 32")
        kwargs["shared_routed_post_scale"] = shared_routed_post_scale
    if num_ai_cores is not None:
        kwargs["num_ai_cores"] = num_ai_cores
    return get_impl_by_name(_RUN, impl)(y, l1_weights, l2_weights, sym_buffer, **kwargs)
