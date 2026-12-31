# SPDX-License-Identifier: Apache-2.0
"""W8A8 output projection and attention-TP sum on A3."""

import torch

from ...attention.o_proj_allreduce import OProjAllReduce
from ...attention.o_proj_allreduce import pack_weight as pack_o_proj_weight
from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

__all__ = ["OProjAllReduce", "o_proj_allreduce", "pack_o_proj_weight"]
_OP = "attention.o_proj_allreduce"
_ARCH = {Generation.ARCH22}
_torch_native_fn = None


@register_impl(_OP, "auto", supported_generations=_ARCH)
@register_impl(_OP, "ascendc", supported_generations=_ARCH)
def _ascendc_impl(x, packed, scale, offset, deq_scale, quant_bias, dynamic, ctx):
    return ctx(x, packed, scale, offset, deq_scale, quant_bias, dynamic)


@register_impl(_OP, "torch_native", supported_generations=_ARCH)
def _torch_native_impl(x, packed, scale, offset, deq_scale, quant_bias, dynamic, ctx):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.attention.o_proj_allreduce import (
            o_proj_allreduce as reference,
        )

        _torch_native_fn = reference
    return _torch_native_fn(
        x, packed, scale, offset, deq_scale, quant_bias, dynamic, ctx
    )


@register_operator(_OP)
def o_proj_allreduce(
    x: torch.Tensor,
    packed: torch.Tensor,
    scale: torch.Tensor,
    offset: torch.Tensor,
    deq_scale: torch.Tensor,
    quant_bias: torch.Tensor,
    dynamic: bool,
    ctx: OProjAllReduce,
    *,
    impl: str = "auto",
) -> torch.Tensor:
    """Return the BF16 [M,N] attention-TP sum of W8A8 output projections.

    x is BF16 or prepared INT8 [M,K], packed is the flat INT8 output of
    pack_o_proj_weight([K,N]). scale and offset are FP32 scalars, except
    prepared dynamic inputs use M FP32 token scales. deq_scale is FP32 [N]
    and quant_bias is INT32 [N]. All ranks must use the same implementation
    and ctx group order. auto selects ascendc. torch_native is for comparison.
    """
    if ctx.workspace is None:
        raise RuntimeError("o_proj HCCL context has been closed")
    return get_impl_by_name(_OP, impl)(
        x, packed, scale, offset, deq_scale, quant_bias, dynamic, ctx
    )
