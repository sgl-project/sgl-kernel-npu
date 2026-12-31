# SPDX-License-Identifier: Apache-2.0
"""BF16 router projection and Top-K selection for routed experts."""

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_OP = "moe.bf16_mega_gate"
_ARCH35 = {Generation.ARCH35}

_gate_fn = None
_reference_fn = None


@register_impl(_OP, "auto", supported_generations=_ARCH35)
@register_impl(_OP, "deep_gemm", supported_generations=_ARCH35)
def _deep_gemm(x, weight, topk, **kwargs):
    global _gate_fn
    if _gate_fn is None:
        from deep_gemm import bf16_mega_gate

        _gate_fn = bf16_mega_gate
    return _gate_fn(
        x, weight, topk, use_shared_as_routed=False, num_shared_experts=0, **kwargs
    )


@register_impl(_OP, "torch_native", supported_generations=_ARCH35)
def _torch_native(*args, **kwargs):
    global _reference_fn
    if _reference_fn is None:
        from ...implementation.torch_native.moe.mega_gate import bf16_mega_gate

        _reference_fn = bf16_mega_gate
    return _reference_fn(*args, **kwargs)


@register_operator(_OP)
def bf16_mega_gate(
    x,
    weight,
    topk,
    *,
    bias=None,
    routed_scaling_factor=1.0,
    mask=None,
    image_bias=None,
    image_token_mask=None,
    fix_routing_mask=None,
    unmapped_topk_idx=None,
    to_physical_map=None,
    logical_count=None,
    ep_rank=0,
    out=None,
    impl="auto",
):
    """Select topk routed experts from BF16 x [T,H] and weight [E,H].

    auto uses DeepGEMM on arch35. FP32 bias and image_bias [E] affect
    selection only. Boolean row masks [T] control validity, image bias and
    fixed routes. Optional int64 unmapped_topk_idx [T,K] is read/write.
    Map IDs via int32 to_physical_map [E,R] and logical_count [E] with
    integer ep_rank. Return (int64 IDs, FP32 scaled weights) [T,K] in out
    when supplied. Masked rows have IDs -1 and zero weights.
    """
    if not 0 < topk <= min(weight.size(0), 32):
        raise ValueError("topk must be in [1, min(num_experts, 32)]")
    if (image_bias is None) != (image_token_mask is None):
        raise ValueError("image_bias and image_token_mask must be supplied together")
    if (to_physical_map is None) != (logical_count is None):
        raise ValueError("to_physical_map and logical_count must be supplied together")
    if fix_routing_mask is not None and unmapped_topk_idx is None:
        raise ValueError("fixed routing requires unmapped_topk_idx")
    return get_impl_by_name(_OP, impl)(
        x,
        weight,
        topk,
        bias=bias,
        routed_scaling_factor=routed_scaling_factor,
        mask=mask,
        image_bias=image_bias,
        image_token_mask=image_token_mask,
        fix_routing_mask=fix_routing_mask,
        unmapped_topk_idx=unmapped_topk_idx,
        to_physical_map=to_physical_map,
        logical_count=logical_count,
        ep_rank=ep_rank,
        out=out,
    )
