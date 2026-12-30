"""Fused DSA index key quantization and packed cache update."""

import torch

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_OP_NAME = "mem_cache.indexer_quant_cache_packed_"
_GENERATIONS = (Generation.ARCH22, Generation.ARCH35)


@register_impl(_OP_NAME, "auto", supported_generations=_GENERATIONS)
@register_impl(_OP_NAME, "ascendc", supported_generations=_GENERATIONS)
def _ascendc_impl(x, slots, cache, *, prefer_grouped):
    torch.ops.npu.sgl_indexer_quant_cache_packed(
        x, slots, cache, prefer_grouped=prefer_grouped
    )


@register_operator(_OP_NAME)
def indexer_quant_cache_packed_(
    x: torch.Tensor,
    slots: torch.Tensor,
    cache: torch.Tensor,
    *,
    prefer_grouped: bool = False,
    impl: str = "auto",
) -> None:
    """Quantize BF16 index keys and update the packed cache in place.

    Each page holds 128 keys followed by their per-token scales. ARCH22
    stores INT8 keys with FP16 scales and ARCH35 stores FP8 keys with FP32
    scales. prefer_grouped hints at contiguous slots for tiling. The kernel
    batches writes only for complete, consecutive groups within a page.
    """
    get_impl_by_name(_OP_NAME, impl)(x, slots, cache, prefer_grouped=prefer_grouped)
