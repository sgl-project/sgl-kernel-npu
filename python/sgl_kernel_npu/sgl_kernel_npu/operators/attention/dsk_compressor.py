"""DeepSeek V4.1 Flash BSH compressor with packed KV and gate projections."""

import torch

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_NAME = "attention.dsk_compressor"


@register_impl(_NAME, "auto", supported_generations=[Generation.ARCH35])
@register_impl(_NAME, "cce", supported_generations=[Generation.ARCH35])
def _cce(x, packed_weight, state_cache, blocks, starts, gamma, ratio, eps):
    if (
        x.ndim != 3
        or x.shape[-1] != 5120
        or x.dtype != torch.bfloat16
        or x.device.type != "npu"
        or not x.is_contiguous()
        or packed_weight.shape != (1024, 5120)
        or packed_weight.device != x.device
        or packed_weight.dtype != x.dtype
        or not packed_weight.is_contiguous()
    ):
        raise ValueError("expected contiguous BF16 x [B,S,5120] and weight [1024,5120]")
    rows = torch.mm(x.flatten(0, 1), packed_weight.T, out_dtype=torch.float32)
    return torch.ops.cce.dsk_compressor(
        rows.view(*x.shape[:2], 1024), state_cache, blocks, starts, gamma, ratio, eps
    )


@register_operator(_NAME)
def dsk_compressor(
    x,
    packed_weight,
    state_cache,
    state_block_table,
    start_pos,
    norm_weight,
    *,
    cmp_ratio=2,
    norm_eps=1e-6,
    impl="auto",
):
    """Project KV and gate together, then pool, RMS-normalize and update the ring.

    Prepack BF16 weights once with torch.cat([wkv, wgate], dim=0).
    Supply BF16 x [B,S,5120], FP32 cache [blocks,8,1024], int32 block IDs
    and nonnegative positions [B], and BF16 gamma [512]. Use distinct valid
    blocks. Each request consumes S rows. Negative block IDs zero-pad output
    without writing state. Output [B,ceil(S/ratio),512] is BF16, with
    floor((start_pos % ratio + S) / ratio) valid rows and zero padding.
    Both decode and prefill use a separate FP32-output GEMM and a CCE kernel.
    """
    return get_impl_by_name(_NAME, impl)(
        x, packed_weight, state_cache, state_block_table, start_pos, norm_weight,
        cmp_ratio, norm_eps,
    )
