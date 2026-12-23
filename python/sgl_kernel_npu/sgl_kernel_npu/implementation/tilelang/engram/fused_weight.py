"""TileLang-Ascend fused Engram gate weights (FP32 product of two gains)."""

from functools import lru_cache

import tilelang
import torch
from tilelang.ascend import language as T
from tilelang.ascend.language import simd as S

from ...utils.device_utils import device_index_of, get_npu_core_counts

_VEC_SIZE = 64
_MAX_STAGES = 3
_MAX_UB_BYTES = 248 * 1024


def can_run_fused_weight(
    weight_hidden: torch.Tensor, weight_embed: torch.Tensor
) -> bool:
    """Metadata-only check for the TileLang fused_weight kernel."""
    if not isinstance(weight_hidden, torch.Tensor) or not isinstance(
        weight_embed, torch.Tensor
    ):
        return False
    if (
        weight_hidden.device.type != "npu"
        or weight_embed.device != weight_hidden.device
    ):
        return False
    if weight_hidden.dtype not in (torch.bfloat16, torch.float32):
        return False
    if weight_embed.dtype != weight_hidden.dtype:
        return False
    if not weight_hidden.is_contiguous() or not weight_embed.is_contiguous():
        return False
    if weight_hidden.ndim != 2 or weight_hidden.shape != weight_embed.shape:
        return False
    hc_mult, hidden_size = weight_hidden.shape
    return hc_mult > 0 and hidden_size > 0 and hidden_size % 128 == 0


@lru_cache(maxsize=None)
def _compile_fused_weight(
    hc_mult: int,
    hidden_size: int,
    dtype: T.dtype,
    num_vec_cores: int,
):
    blk_d = 256 if hidden_size % 256 == 0 else 128
    num_tiles = hidden_size // blk_d
    num_stages = _MAX_STAGES

    @T.prim_func
    def engram_fused_weight_kernel_asc(
        weight_hidden: T.Tensor((hc_mult, hidden_size), dtype),
        weight_embed: T.Tensor((hc_mult, hidden_size), dtype),
        weight_fused: T.Tensor((hc_mult, hidden_size), T.float32),
    ):
        with T.Kernel(num_vec_cores) as core_id:
            hidden_ub = T.alloc_shared((blk_d,), dtype)
            embed_ub = T.alloc_shared((blk_d,), dtype)
            fused_ub = T.alloc_shared((blk_d,), T.float32)
            T.annotate_buffer_versions(
                {
                    hidden_ub: num_stages,
                    embed_ub: num_stages,
                    fused_ub: num_stages,
                }
            )
            for head, tile in T.Persistent(
                [hc_mult, num_tiles],
                num_vec_cores,
                core_id,
                group_size=1,
                num_stages=num_stages,
            ):
                offset = tile * blk_d
                T.copy(weight_hidden[head, offset : offset + blk_d], hidden_ub)
                T.copy(weight_embed[head, offset : offset + blk_d], embed_ub)
                with T.SimdVF():
                    m32 = S.pset(32, "PAT_ALL")
                    for chunk in T.unroll(blk_d // _VEC_SIZE, explicit=True):
                        chunk_offset = chunk * _VEC_SIZE
                        if dtype == T.bfloat16:
                            hidden_f32 = S.vcvt(
                                S.vld(hidden_ub[chunk_offset], "UNPK_B16"),
                                T.float32,
                                m32,
                            )
                            embed_f32 = S.vcvt(
                                S.vld(embed_ub[chunk_offset], "UNPK_B16"),
                                T.float32,
                                m32,
                            )
                        else:
                            hidden_f32 = S.vld(hidden_ub[chunk_offset])
                            embed_f32 = S.vld(embed_ub[chunk_offset])
                        S.vsts(
                            fused_ub[chunk_offset],
                            S.vmul(hidden_f32, embed_f32, m32),
                            m32,
                            "NORM_B32",
                        )
                T.copy(fused_ub, weight_fused[head, offset : offset + blk_d])

    return tilelang.compile(engram_fused_weight_kernel_asc, target="ascend")


def fused_weight(
    weight_hidden: torch.Tensor, weight_embed: torch.Tensor
) -> torch.Tensor:
    """Compute ``weight_hidden * weight_embed`` in FP32 on Ascend 950."""
    if not can_run_fused_weight(weight_hidden, weight_embed):
        raise ValueError(
            "fused_weight requires two contiguous NPU tensors with the same shape, "
            "dtype in (bfloat16, float32), and hidden_size divisible by 128"
        )
    hc_mult, hidden_size = weight_hidden.shape
    weight_fused = torch.empty(
        (hc_mult, hidden_size),
        dtype=torch.float32,
        device=weight_hidden.device,
    )
    _, num_vec_cores = get_npu_core_counts(device_index_of(weight_hidden))
    kernel = _compile_fused_weight(
        hc_mult,
        hidden_size,
        T.dtype(weight_hidden.dtype),
        num_vec_cores,
    )
    kernel(weight_hidden, weight_embed, weight_fused)
    return weight_fused
