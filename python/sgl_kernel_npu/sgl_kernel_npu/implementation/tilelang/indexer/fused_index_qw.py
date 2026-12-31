# SPDX-License-Identifier: Apache-2.0
# Adapted from randgun/sglang@7984c82f6b, npu/dsv4/decode_index_qw.py.
"""Index Q and head-weight epilogue for DeepSeek V4.1 Decode on Ascend 950.

The SIMD RoPE and MXFP4 packing follow randgun/sglang#73 and DeepInfer's
Ascend fused_transform.py.
"""

import tilelang
import torch
from tilelang.ascend import language as T
from tilelang.ascend.language import simd as S

from ...utils.device_utils import get_npu_core_counts


@tilelang.jit(
    target="ascend",
    pass_configs={tilelang.PassConfigKey.TIR_DISABLE_VECTORIZE: True},
)
def _index_q_kernel(
    heads: int,
    row_stride: int,
    weight_scale: float,
    native_weights: bool,
    cores: int,
):
    # Decode and Verify graph buckets share the specialization. The QKV row
    # stride and weight output precision are fixed for each specialization.
    tokens = T.dynamic("tokens")
    weight_dtype = T.bfloat16 if native_weights else T.float32

    @T.prim_func
    def dsv41_index_qw_epilogue(
        q: T.StridedTensor((tokens, heads, 128), (row_stride, 128, 1), T.bfloat16),
        cos: T.Tensor((tokens, 64), T.bfloat16),
        sin: T.Tensor((tokens, 64), T.bfloat16),
        packed: T.Tensor((tokens, heads, 128), T.float4_e2m1fn),
        scales: T.Tensor((tokens, heads, 4), T.uint8),
        w_raw: T.Tensor((tokens, heads), T.bfloat16),
        w_out: T.Tensor((tokens, heads), weight_dtype),
    ):
        with T.Kernel(cores) as core:
            input_ub = T.alloc_shared((heads, 128), T.bfloat16)
            cos_ub = T.alloc_shared((128,), T.bfloat16)
            sin_ub = T.alloc_shared((128,), T.bfloat16)
            packed_ub = T.alloc_shared((heads, 128), T.float4_e2m1fn)
            scales_ub = T.alloc_shared((heads, 32), T.uint8)
            w_in_ub = T.alloc_shared((128,), T.bfloat16)
            w_out_ub = T.alloc_shared((128,), weight_dtype)
            # Keep all heads of a token together. They use the same rotary
            # coefficients and a single row of projection weights.
            for token in T.serial(core, tokens, cores):
                T.copy(q[token, :, :], input_ub)
                T.copy(cos[token, :], cos_ub[:64])
                T.copy(sin[token, :], sin_ub[:64])
                with T.SimdVF():
                    lane = S.vci(0, T.int32)
                    angle = S.vand(lane, S.vdup(31, T.int32))
                    c = S.vselr(S.vcvt(S.vld(cos_ub[0]), T.float32, part=0), angle)
                    s = S.vselr(S.vcvt(S.vld(sin_ub[0]), T.float32, part=0), angle)
                    prefix = S.pset(32, "PAT_VL32")
                    packed_mask = S.pset(32)
                    scale_mask = S.pset(32, "PAT_VL4")
                    group = S.vshrs(T.reinterpret(lane, "uint32x64"), 4)
                    for head in T.serial(T.uint16(heads)):
                        raw = S.vld(input_ub[head, 0])
                        even = S.vcvt(raw, T.float32, part=0)
                        odd = S.vcvt(raw, T.float32, part=1)
                        rot_even = S.vsub(S.vmul(even, c), S.vmul(odd, s))
                        rot_odd = S.vadd(S.vmul(odd, c), S.vmul(even, s))
                        # RoPE affects the last 64 features. Round the result
                        # to BF16 before computing the MXFP4 scales.
                        even_bf = S.vcvt(
                            S.vsel(even, rot_even, prefix), T.bfloat16, part=0
                        )
                        odd_bf = S.vcvt(
                            S.vsel(odd, rot_odd, prefix), T.bfloat16, part=1
                        )
                        rounded = T.reinterpret(
                            S.vor(  # codespell:ignore vor
                                T.reinterpret(even_bf, "uint16x128"),
                                T.reinterpret(odd_bf, "uint16x128"),
                            ),
                            "bfloat16x128",
                        )
                        amax16 = S.vcgmax(
                            S.vand(
                                T.reinterpret(rounded, "uint16x128"),
                                S.vdup(0x7FFF, T.uint16),
                            )
                        )
                        zeros = S.vdup(0, T.uint16)
                        amax16, _ = S.vintlv(zeros, amax16)
                        a, b = S.vdintlv(
                            T.reinterpret(amax16, "uint32x64"),
                            T.reinterpret(amax16, "uint32x64"),
                        )
                        amax = S.vmax(a, b)
                        # OCP scale exponent = exponent(amax) - emax(E2M1).
                        sf = S.vmaxs(
                            S.vsub(
                                T.reinterpret(S.vshrs(amax, 23), "int32x64"),
                                S.vdup(2, T.int32),
                            ),
                            0,
                        )
                        inv_bits = S.vshls(
                            S.vsub(S.vdup(254, T.int32), S.vmaxs(sf, 1)), 23
                        )
                        inv = T.reinterpret(
                            S.vselr(T.reinterpret(inv_bits, "uint32x64"), group),
                            "float32x64",
                        )
                        inv_even = S.vcvt(inv, T.bfloat16, part=0)
                        inv_odd = S.vcvt(inv, T.bfloat16, part=1)
                        inv_bf = T.reinterpret(
                            S.vor(  # codespell:ignore vor
                                T.reinterpret(inv_even, "uint16x128"),
                                T.reinterpret(inv_odd, "uint16x128"),
                            ),
                            "bfloat16x128",
                        )
                        values = S.vcvt(S.vmul(rounded, inv_bf), T.float4_e2m1fn)
                        S.vsts(
                            packed_ub[head, 0],
                            values,
                            packed_mask,
                            dist="PK4_B32",
                            extent=128,
                        )
                        S.vsts(
                            scales_ub[head, 0],
                            T.reinterpret(sf, "uint8x256"),
                            scale_mask,
                            dist="PK4_B32",
                            extent=4,
                        )
                T.copy(
                    packed_ub,
                    packed[token, :, :],
                )
                T.copy(
                    scales_ub[:, :4],
                    scales[token, :, :],
                )

                T.copy(w_raw[token, :], w_in_ub[:heads])
                with T.SimdVF():
                    w_bf16 = S.vld(w_in_ub[0])
                    w_even = S.vmuls(S.vcvt(w_bf16, T.float32, part=0), weight_scale)
                    w_odd = S.vmuls(S.vcvt(w_bf16, T.float32, part=1), weight_scale)
                    # Both consumers see the BF16 rounding from head_weights.
                    w_even_rounded = S.vcvt(w_even, T.bfloat16, part=0)
                    w_odd_rounded = S.vcvt(w_odd, T.bfloat16, part=1)
                    if native_weights:
                        w_staged = T.reinterpret(
                            S.vor(  # codespell:ignore vor
                                T.reinterpret(w_even_rounded, "uint16x128"),
                                T.reinterpret(w_odd_rounded, "uint16x128"),
                            ),
                            "bfloat16x128",
                        )
                        w_mask = S.pset(16, "PAT_VL32")
                        S.vsts(
                            w_out_ub[0],
                            w_staged,
                            w_mask,
                            dist="NORM_B16",
                            extent=heads,
                        )
                    else:
                        w_lo, _ = S.vintlv(
                            S.vcvt(w_even_rounded, T.float32, part=0),
                            S.vcvt(w_odd_rounded, T.float32, part=1),
                        )
                        w_mask_f32 = S.pset(32, "PAT_VL32")
                        S.vsts(
                            w_out_ub[0],
                            w_lo,
                            w_mask_f32,
                            dist="NORM_B32",
                            extent=heads,
                        )
                T.copy(w_out_ub[:heads], w_out[token, :])

    return dsv41_index_qw_epilogue


def fused_index_qw(
    q: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    w: torch.Tensor,
    weight_scale: float,
    native_weights: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack strided V4.1 Index Q and scale the dense BF16 head weights.

    The Q input has 32 heads of 128 features. The returned Q stores two FP4
    values per byte and its four E8M0 scales use the indexer's 2-by-2 layout.
    Both weight outputs round through BF16 before the optional FP32 cast.
    """
    tokens, heads, _ = q.shape
    packed = torch.empty((tokens, heads, 64), dtype=torch.uint8, device=q.device)
    scales = torch.empty((tokens, heads, 2, 2), dtype=torch.uint8, device=q.device)
    weight_dtype = torch.bfloat16 if native_weights else torch.float32
    weights = torch.empty((tokens, heads), dtype=weight_dtype, device=q.device)
    if tokens == 0:
        return packed, scales, weights
    _, cores = get_npu_core_counts(q.device.index)
    _index_q_kernel(heads, q.stride(0), weight_scale, native_weights, cores)(
        q,
        cos.view(tokens, 64),
        sin.view(tokens, 64),
        packed.view(torch.int8),
        scales.view(tokens, heads, 4),
        w,
        weights,
    )
    return packed, scales, weights
