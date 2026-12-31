# SPDX-License-Identifier: Apache-2.0
"""BF16 router projection and Top-K selection for routed experts."""

from functools import cache

import torch

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_OP = "moe.bf16_mega_gate"
_ARCH35 = {Generation.ARCH35}


@cache
def _gate():
    from deep_gemm import bf16_mega_gate

    return bf16_mega_gate


@cache
def _reference():
    from ...implementation.torch_native.moe.mega_gate import bf16_mega_gate

    return bf16_mega_gate


@register_impl(_OP, "auto", supported_generations=_ARCH35)
@register_impl(_OP, "deep_gemm", supported_generations=_ARCH35)
def _deep_gemm(x, weight, topk, **kwargs):
    return _gate()(
        x, weight, topk, use_shared_as_routed=False, num_shared_experts=0, **kwargs
    )


@register_impl(_OP, "torch_native", supported_generations=_ARCH35)
def _torch_native(*args, **kwargs):
    return _reference()(*args, **kwargs)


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
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        raise TypeError("x and weight must be BF16")
    if x.ndim != 2 or weight.ndim != 2 or x.size(1) != weight.size(1):
        raise ValueError("expected x [T,H] and weight [E,H]")
    rows, hidden = x.shape
    experts = weight.size(0)
    if rows > 2**20 or not hidden or hidden % 128:
        raise ValueError("T must be <= 2**20 and H a positive multiple of 128")
    if not 0 < experts <= 512 or experts % 4:
        raise ValueError("E must be a multiple of 4 in [4, 512]")
    if not 0 < topk <= min(experts, 32):
        raise ValueError("topk must be in [1, min(num_experts, 32)]")
    if (image_bias is None) != (image_token_mask is None):
        raise ValueError("image_bias and image_token_mask must be supplied together")
    if (to_physical_map is None) != (logical_count is None):
        raise ValueError("to_physical_map and logical_count must be supplied together")
    if fix_routing_mask is not None and unmapped_topk_idx is None:
        raise ValueError("fixed routing requires unmapped_topk_idx")
    if out is not None and unmapped_topk_idx is not None and rows:
        # Logical IDs and remapped IDs must survive the same call.
        logical = unmapped_topk_idx
        ids = out[0]
        start = logical.data_ptr()
        end = start + ((rows - 1) * logical.stride(0) + topk) * logical.element_size()
        if ids.data_ptr() < end and start < ids.data_ptr() + ids.nbytes:
            raise ValueError("out IDs must not overlap unmapped_topk_idx")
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
