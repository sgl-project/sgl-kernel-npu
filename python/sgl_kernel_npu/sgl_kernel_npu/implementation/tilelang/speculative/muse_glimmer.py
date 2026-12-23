# SPDX-License-Identifier: Apache-2.0
"""TileLang-Ascend (T.SimdVF) fused kernels for Muse Glimmer 1.5 & DFlash on Ascend 950.

Fuses:
1. ``fused_split_qkv_qknorm_rope_kvcache`` (decode / target_verify):
   QKV[T, C] -> Q_out[T, Hq*D] + in-place K/V scatter into paged KV cache,
   performing split + weightless QK-RMSNorm + optional NeoX RoPE in one kernel.
2. ``fused_split_qkv_qknorm_rope`` (prefill / extend):
   QKV[T, C] -> contiguous Q[T, Hq*D], K[T, Hkv*D], V[T, Hkv*D].
3. ``fused_sigmoid_mul_mx_quant``:
   Fused ``mx_quant(x * sigmoid(gate_src[:, gate_offset:gate_offset+D]))``.
4. ``fused_postnorm_add_prenorm_mxquant``:
   Fused post-norm + residual add (BF16-exact RMS parity) + pre-norm + MXFP8 quant.
5. ``tilelang_dflash_grouped_conv``:
   2-tap DFlash grouped convolution.
6. ``fused_scale_softcap_to_fp32``:
   Fused BF16-rounded logit scaling + FP32 tanh softcapping.
7. ``fused_bf16_argmax``:
   Direct BF16 row argmax preserving BF16 logit scale rounding and optional softcap.
8. ``fused_bf16_topk16``:
   Single-pass NaN-safe BF16 exact top-16.
9. ``fused_draft_split_qkv_qknorm_rope`` / ``fused_draft_split_qkv_qknorm_rope_kvcache``:
   Draft QKV split + weighted QK-RMSNorm + NeoX RoPE (+ optional KV cache scatter).
10. ``fused_dflash_conv_finish_add_rmsnorm``:
    DFlash grouped-conv finish + residual add + RMSNorm.
11. ``fused_draft_kv_knorm_rope_store`` / ``fused_draft_kv_knorm_rope_store_all_layers``:
    Draft target-hidden KV slice + weighted K-RMSNorm + NeoX RoPE + KV cache store
    (single-layer and fused 5-layer single-launch variants).
12. ``fused_dflash_selector_walk_and_confidence``:
    On-the-fly single-path DFlash CandidateSelector walk + acceptance confidence.
13. ``fused_bf16_softcap_lse`` & ``fused_dflash_sparse_chain_accept``:
    Single-pass BF16 softcap logsumexp and fused sparse non-greedy chain verify.
"""

# Note: do NOT enable ``from __future__ import annotations`` here because
# TileLang's ``@T.prim_func`` evaluates parameter type annotations against
# closure constants at decoration time.

import math
from functools import lru_cache
from typing import Optional, Tuple

import torch

from ....operators.utils.tilelang_utils import tilelang_available
from ...utils.device_utils import device_index_of, get_npu_core_counts

_TILELANG_AVAILABLE = False
try:
    import tilelang
    import tilelang.ascend.language as T
    from tilelang.ascend.language import simd as S

    _TILELANG_AVAILABLE = True
except Exception:
    tilelang = None
    T = None
    S = None

_VL = 64
_HEAD_DIM = 128
# Conservative per-kernel Ascend 950 (248 KB UB) dimension ceilings.
_MAX_Q_HEADS = 64
_MAX_KV_HEADS = 32
_MAX_HIDDEN_DIM = 8192

# Verified Ascend 950 (dav-3510) BiSheng device flags for pure MTE3/VF kernels:
# - --cce-no-dcache-flush removes wasted DCCI exit flushes (~239 launches/round)
# - vec-misched=2, aggressive-aa, vf-fusion improve VLOOPV2 scheduling & UB AA.
_ARCH35_BISHENG_COMPILE_FLAGS = [
    "-mllvm",
    "--cce-no-dcache-flush",
    "-mllvm",
    "--cce-aicore-vec-misched=2",
    "-mllvm",
    "--ascend-aggressive-aa",
    "-mllvm",
    "--cce-vf-aa-between-iters=true",
    "-mllvm",
    "--cce-vf-enable-vf-fusion",
    "-mllvm",
    "--cce-vf-enable-ldunpk-pkst-merge",
    "-mllvm",
    "--cce-vf-enable-vec-ldstpair-promotion",
]


def _compile_tl(func, pass_cfg):
    return tilelang.compile(
        func,
        target="ascend",
        pass_configs=pass_cfg,
        compile_flags=_ARCH35_BISHENG_COMPILE_FLAGS,
    )


def is_tilelang_ascend_available() -> bool:
    """Whether TileLang-Ascend is importable and enabled for arch35."""
    return bool(_TILELANG_AVAILABLE and tilelang is not None and tilelang_available())


def _get_num_aiv(tensor: torch.Tensor) -> int:
    _, num_aiv = get_npu_core_counts(device_index_of(tensor))
    return num_aiv


def _choose_q_chunks(num_q_heads: int) -> int:
    for c in (2, 1):
        if num_q_heads % c == 0:
            return c
    return 1


def _torch_float_dtype_name(t: torch.Tensor) -> Optional[str]:
    if t.dtype == torch.bfloat16:
        return "bfloat16"
    if t.dtype == torch.float32:
        return "float32"
    return None


@lru_cache(None)
def _compile_split_qkv_qknorm_rope_kvcache(
    num_aiv: int,
    qkv_cols: int,
    num_q_heads: int,
    num_kv_heads: int,
    use_rope: bool,
    q_chunks: int,
    pos_dtype: str,
    loc_dtype: str,
    cs_dtype: str = "bfloat16",
):
    D = _HEAD_DIM
    VL = _VL
    Q_SIZE = num_q_heads * D
    KV_SIZE = num_kv_heads * D
    QH_CHUNK = num_q_heads // q_chunks
    Q_CHUNK_ELEMS = QH_CHUNK * D
    TASKS_PER_ROW = q_chunks + 1
    INV_D = 1.0 / float(D)
    cs_is_bf16 = cs_dtype == "bfloat16"

    pass_cfg = {"tl.enable_fast_math": True}
    R_dyn = T.dynamic("R")
    MAX_POS_dyn = T.dynamic("MAX_POS")
    S_KV_dyn = T.dynamic("S_KV")

    if use_rope:

        @T.prim_func
        def main_rope(
            QKV: T.Tensor((R_dyn, qkv_cols), "bfloat16"),
            POS: T.Tensor((R_dyn,), pos_dtype),
            COS_SIN: T.Tensor((MAX_POS_dyn, D), cs_dtype),
            KV_LOC: T.Tensor((R_dyn,), loc_dtype),
            Q_OUT: T.Tensor((R_dyn, Q_SIZE), "bfloat16"),
            K_CACHE: T.Tensor((S_KV_dyn, KV_SIZE), "bfloat16"),
            V_CACHE: T.Tensor((S_KV_dyn, KV_SIZE), "bfloat16"),
            R_s: T.int32,
            eps_s: T.float32,
        ):
            with T.Kernel(num_aiv) as bx:
                q_in_ub = T.alloc_shared((Q_CHUNK_ELEMS,), "bfloat16")
                q_out_ub = T.alloc_shared((Q_CHUNK_ELEMS,), "bfloat16")
                k_in_ub = T.alloc_shared((KV_SIZE,), "bfloat16")
                k_out_ub = T.alloc_shared((KV_SIZE,), "bfloat16")
                v_ub = T.alloc_shared((KV_SIZE,), "bfloat16")
                cs_ub = T.alloc_shared((D,), cs_dtype)

                total_tasks = R_s * TASKS_PER_ROW
                if bx < total_tasks:
                    num_iters = (total_tasks - bx + num_aiv - 1) // num_aiv
                    for it in T.Pipelined(num_iters, num_stages=2):
                        t_id = bx + it * num_aiv
                        row = t_id // TASKS_PER_ROW
                        chunk = t_id % TASKS_PER_ROW
                        pos = POS[row]
                        if chunk < q_chunks:
                            col0 = chunk * Q_CHUNK_ELEMS
                            T.copy(QKV[row, col0 : col0 + Q_CHUNK_ELEMS], q_in_ub)
                            T.copy(COS_SIN[pos, 0:D], cs_ub)
                            with T.SimdVF():
                                m32 = S.pset(32, "PAT_ALL")
                                one_v = S.vdup(T.float32(1.0), "float32", m32)
                                cos_v = (
                                    S.vcvt(S.vld(cs_ub[0], "UNPK_B16"), "float32", m32)
                                    if cs_is_bf16
                                    else S.vld(cs_ub[0])
                                )
                                sin_v = (
                                    S.vcvt(S.vld(cs_ub[VL], "UNPK_B16"), "float32", m32)
                                    if cs_is_bf16
                                    else S.vld(cs_ub[VL])
                                )
                                for h in T.serial(QH_CHUNK):
                                    off = h * D
                                    x0 = S.vcvt(
                                        S.vld(q_in_ub[off], "UNPK_B16"), "float32", m32
                                    )
                                    x1 = S.vcvt(
                                        S.vld(q_in_ub[off + VL], "UNPK_B16"),
                                        "float32",
                                        m32,
                                    )
                                    sq = S.vcadd(
                                        S.vadd(
                                            S.vmul(x0, x0, m32),
                                            S.vmul(x1, x1, m32),
                                            m32,
                                        ),
                                        m32,
                                    )
                                    var_v = S.vadds(
                                        S.vmuls(sq, T.float32(INV_D), m32), eps_s, m32
                                    )
                                    rstd_v = S.vdupv(
                                        S.vdiv(
                                            one_v,
                                            S.vsqrt(var_v, m32, precision="ftz_true"),
                                            m32,
                                            precision="ftz_true",
                                        ),
                                        m32,
                                    )
                                    y0 = S.vmul(x0, rstd_v, m32)
                                    y1 = S.vmul(x1, rstd_v, m32)
                                    o0 = S.vsub(
                                        S.vmul(y0, cos_v, m32),
                                        S.vmul(y1, sin_v, m32),
                                        m32,
                                    )
                                    o1 = S.vadd(
                                        S.vmul(y0, sin_v, m32),
                                        S.vmul(y1, cos_v, m32),
                                        m32,
                                    )
                                    S.vsts(
                                        q_out_ub[off],
                                        S.vcvt(o0, "bfloat16", m32),
                                        m32,
                                        "PK_B32",
                                    )
                                    S.vsts(
                                        q_out_ub[off + VL],
                                        S.vcvt(o1, "bfloat16", m32),
                                        m32,
                                        "PK_B32",
                                    )
                            T.copy(q_out_ub, Q_OUT[row, col0 : col0 + Q_CHUNK_ELEMS])
                        else:
                            slot = KV_LOC[row]
                            if slot >= 0:
                                T.copy(QKV[row, Q_SIZE : Q_SIZE + KV_SIZE], k_in_ub)
                                T.copy(
                                    QKV[row, Q_SIZE + KV_SIZE : Q_SIZE + 2 * KV_SIZE],
                                    v_ub,
                                )
                                T.copy(COS_SIN[pos, 0:D], cs_ub)
                                with T.SimdVF():
                                    m32 = S.pset(32, "PAT_ALL")
                                    one_v = S.vdup(T.float32(1.0), "float32", m32)
                                    cos_v = (
                                        S.vcvt(
                                            S.vld(cs_ub[0], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        )
                                        if cs_is_bf16
                                        else S.vld(cs_ub[0])
                                    )
                                    sin_v = (
                                        S.vcvt(
                                            S.vld(cs_ub[VL], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        )
                                        if cs_is_bf16
                                        else S.vld(cs_ub[VL])
                                    )
                                    for h in T.serial(num_kv_heads):
                                        off = h * D
                                        x0 = S.vcvt(
                                            S.vld(k_in_ub[off], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        )
                                        x1 = S.vcvt(
                                            S.vld(k_in_ub[off + VL], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        )
                                        sq = S.vcadd(
                                            S.vadd(
                                                S.vmul(x0, x0, m32),
                                                S.vmul(x1, x1, m32),
                                                m32,
                                            ),
                                            m32,
                                        )
                                        var_v = S.vadds(
                                            S.vmuls(sq, T.float32(INV_D), m32),
                                            eps_s,
                                            m32,
                                        )
                                        rstd_v = S.vdupv(
                                            S.vdiv(
                                                one_v,
                                                S.vsqrt(
                                                    var_v, m32, precision="ftz_true"
                                                ),
                                                m32,
                                                precision="ftz_true",
                                            ),
                                            m32,
                                        )
                                        y0 = S.vmul(x0, rstd_v, m32)
                                        y1 = S.vmul(x1, rstd_v, m32)
                                        o0 = S.vsub(
                                            S.vmul(y0, cos_v, m32),
                                            S.vmul(y1, sin_v, m32),
                                            m32,
                                        )
                                        o1 = S.vadd(
                                            S.vmul(y0, sin_v, m32),
                                            S.vmul(y1, cos_v, m32),
                                            m32,
                                        )
                                        S.vsts(
                                            k_out_ub[off],
                                            S.vcvt(o0, "bfloat16", m32),
                                            m32,
                                            "PK_B32",
                                        )
                                        S.vsts(
                                            k_out_ub[off + VL],
                                            S.vcvt(o1, "bfloat16", m32),
                                            m32,
                                            "PK_B32",
                                        )
                                T.copy(k_out_ub, K_CACHE[slot, 0:KV_SIZE])
                                T.copy(v_ub, V_CACHE[slot, 0:KV_SIZE])

        return _compile_tl(main_rope, pass_cfg)

    @T.prim_func
    def main_nope(
        QKV: T.Tensor((R_dyn, qkv_cols), "bfloat16"),
        KV_LOC: T.Tensor((R_dyn,), loc_dtype),
        Q_OUT: T.Tensor((R_dyn, Q_SIZE), "bfloat16"),
        K_CACHE: T.Tensor((S_KV_dyn, KV_SIZE), "bfloat16"),
        V_CACHE: T.Tensor((S_KV_dyn, KV_SIZE), "bfloat16"),
        R_s: T.int32,
        eps_s: T.float32,
    ):
        with T.Kernel(num_aiv) as bx:
            q_in_ub = T.alloc_shared((Q_CHUNK_ELEMS,), "bfloat16")
            q_out_ub = T.alloc_shared((Q_CHUNK_ELEMS,), "bfloat16")
            k_in_ub = T.alloc_shared((KV_SIZE,), "bfloat16")
            k_out_ub = T.alloc_shared((KV_SIZE,), "bfloat16")
            v_ub = T.alloc_shared((KV_SIZE,), "bfloat16")

            total_tasks = R_s * TASKS_PER_ROW
            if bx < total_tasks:
                num_iters = (total_tasks - bx + num_aiv - 1) // num_aiv
                for it in T.Pipelined(num_iters, num_stages=2):
                    t_id = bx + it * num_aiv
                    row = t_id // TASKS_PER_ROW
                    chunk = t_id % TASKS_PER_ROW
                    if chunk < q_chunks:
                        col0 = chunk * Q_CHUNK_ELEMS
                        T.copy(QKV[row, col0 : col0 + Q_CHUNK_ELEMS], q_in_ub)
                        with T.SimdVF():
                            m32 = S.pset(32, "PAT_ALL")
                            one_v = S.vdup(T.float32(1.0), "float32", m32)
                            for h in T.serial(QH_CHUNK):
                                off = h * D
                                x0 = S.vcvt(
                                    S.vld(q_in_ub[off], "UNPK_B16"), "float32", m32
                                )
                                x1 = S.vcvt(
                                    S.vld(q_in_ub[off + VL], "UNPK_B16"),
                                    "float32",
                                    m32,
                                )
                                sq = S.vcadd(
                                    S.vadd(
                                        S.vmul(x0, x0, m32),
                                        S.vmul(x1, x1, m32),
                                        m32,
                                    ),
                                    m32,
                                )
                                var_v = S.vadds(
                                    S.vmuls(sq, T.float32(INV_D), m32), eps_s, m32
                                )
                                rstd_v = S.vdupv(
                                    S.vdiv(
                                        one_v,
                                        S.vsqrt(var_v, m32, precision="ftz_true"),
                                        m32,
                                        precision="ftz_true",
                                    ),
                                    m32,
                                )
                                S.vsts(
                                    q_out_ub[off],
                                    S.vcvt(S.vmul(x0, rstd_v, m32), "bfloat16", m32),
                                    m32,
                                    "PK_B32",
                                )
                                S.vsts(
                                    q_out_ub[off + VL],
                                    S.vcvt(S.vmul(x1, rstd_v, m32), "bfloat16", m32),
                                    m32,
                                    "PK_B32",
                                )
                        T.copy(q_out_ub, Q_OUT[row, col0 : col0 + Q_CHUNK_ELEMS])
                    else:
                        slot = KV_LOC[row]
                        if slot >= 0:
                            T.copy(QKV[row, Q_SIZE : Q_SIZE + KV_SIZE], k_in_ub)
                            T.copy(
                                QKV[row, Q_SIZE + KV_SIZE : Q_SIZE + 2 * KV_SIZE],
                                v_ub,
                            )
                            with T.SimdVF():
                                m32 = S.pset(32, "PAT_ALL")
                                one_v = S.vdup(T.float32(1.0), "float32", m32)
                                for h in T.serial(num_kv_heads):
                                    off = h * D
                                    x0 = S.vcvt(
                                        S.vld(k_in_ub[off], "UNPK_B16"),
                                        "float32",
                                        m32,
                                    )
                                    x1 = S.vcvt(
                                        S.vld(k_in_ub[off + VL], "UNPK_B16"),
                                        "float32",
                                        m32,
                                    )
                                    sq = S.vcadd(
                                        S.vadd(
                                            S.vmul(x0, x0, m32),
                                            S.vmul(x1, x1, m32),
                                            m32,
                                        ),
                                        m32,
                                    )
                                    var_v = S.vadds(
                                        S.vmuls(sq, T.float32(INV_D), m32),
                                        eps_s,
                                        m32,
                                    )
                                    rstd_v = S.vdupv(
                                        S.vdiv(
                                            one_v,
                                            S.vsqrt(var_v, m32, precision="ftz_true"),
                                            m32,
                                            precision="ftz_true",
                                        ),
                                        m32,
                                    )
                                    S.vsts(
                                        k_out_ub[off],
                                        S.vcvt(
                                            S.vmul(x0, rstd_v, m32), "bfloat16", m32
                                        ),
                                        m32,
                                        "PK_B32",
                                    )
                                    S.vsts(
                                        k_out_ub[off + VL],
                                        S.vcvt(
                                            S.vmul(x1, rstd_v, m32), "bfloat16", m32
                                        ),
                                        m32,
                                        "PK_B32",
                                    )
                            T.copy(k_out_ub, K_CACHE[slot, 0:KV_SIZE])
                            T.copy(v_ub, V_CACHE[slot, 0:KV_SIZE])

    return _compile_tl(main_nope, pass_cfg)


@lru_cache(None)
def _compile_split_qkv_qknorm_rope(
    num_aiv: int,
    qkv_cols: int,
    num_q_heads: int,
    num_kv_heads: int,
    use_rope: bool,
    q_chunks: int,
    pos_dtype: str,
    cs_dtype: str = "bfloat16",
):
    D = _HEAD_DIM
    VL = _VL
    Q_SIZE = num_q_heads * D
    KV_SIZE = num_kv_heads * D
    QH_CHUNK = num_q_heads // q_chunks
    Q_CHUNK_ELEMS = QH_CHUNK * D
    TASKS_PER_ROW = q_chunks + 1
    INV_D = 1.0 / float(D)
    cs_is_bf16 = cs_dtype == "bfloat16"

    pass_cfg = {"tl.enable_fast_math": True}
    R_dyn = T.dynamic("R")
    MAX_POS_dyn = T.dynamic("MAX_POS")

    if use_rope:

        @T.prim_func
        def main_rope_out(
            QKV: T.Tensor((R_dyn, qkv_cols), "bfloat16"),
            POS: T.Tensor((R_dyn,), pos_dtype),
            COS_SIN: T.Tensor((MAX_POS_dyn, D), cs_dtype),
            Q_OUT: T.Tensor((R_dyn, Q_SIZE), "bfloat16"),
            K_OUT: T.Tensor((R_dyn, KV_SIZE), "bfloat16"),
            V_OUT: T.Tensor((R_dyn, KV_SIZE), "bfloat16"),
            R_s: T.int32,
            eps_s: T.float32,
        ):
            with T.Kernel(num_aiv) as bx:
                q_in_ub = T.alloc_shared((Q_CHUNK_ELEMS,), "bfloat16")
                q_out_ub = T.alloc_shared((Q_CHUNK_ELEMS,), "bfloat16")
                k_in_ub = T.alloc_shared((KV_SIZE,), "bfloat16")
                k_out_ub = T.alloc_shared((KV_SIZE,), "bfloat16")
                v_ub = T.alloc_shared((KV_SIZE,), "bfloat16")
                cs_ub = T.alloc_shared((D,), cs_dtype)

                total_tasks = R_s * TASKS_PER_ROW
                if bx < total_tasks:
                    num_iters = (total_tasks - bx + num_aiv - 1) // num_aiv
                    for it in T.Pipelined(num_iters, num_stages=2):
                        t_id = bx + it * num_aiv
                        row = t_id // TASKS_PER_ROW
                        chunk = t_id % TASKS_PER_ROW
                        pos = POS[row]
                        if chunk < q_chunks:
                            col0 = chunk * Q_CHUNK_ELEMS
                            T.copy(QKV[row, col0 : col0 + Q_CHUNK_ELEMS], q_in_ub)
                            T.copy(COS_SIN[pos, 0:D], cs_ub)
                            with T.SimdVF():
                                m32 = S.pset(32, "PAT_ALL")
                                one_v = S.vdup(T.float32(1.0), "float32", m32)
                                cos_v = (
                                    S.vcvt(S.vld(cs_ub[0], "UNPK_B16"), "float32", m32)
                                    if cs_is_bf16
                                    else S.vld(cs_ub[0])
                                )
                                sin_v = (
                                    S.vcvt(S.vld(cs_ub[VL], "UNPK_B16"), "float32", m32)
                                    if cs_is_bf16
                                    else S.vld(cs_ub[VL])
                                )
                                for h in T.serial(QH_CHUNK):
                                    off = h * D
                                    x0 = S.vcvt(
                                        S.vld(q_in_ub[off], "UNPK_B16"), "float32", m32
                                    )
                                    x1 = S.vcvt(
                                        S.vld(q_in_ub[off + VL], "UNPK_B16"),
                                        "float32",
                                        m32,
                                    )
                                    sq = S.vcadd(
                                        S.vadd(
                                            S.vmul(x0, x0, m32),
                                            S.vmul(x1, x1, m32),
                                            m32,
                                        ),
                                        m32,
                                    )
                                    var_v = S.vadds(
                                        S.vmuls(sq, T.float32(INV_D), m32), eps_s, m32
                                    )
                                    rstd_v = S.vdupv(
                                        S.vdiv(
                                            one_v,
                                            S.vsqrt(var_v, m32, precision="ftz_true"),
                                            m32,
                                            precision="ftz_true",
                                        ),
                                        m32,
                                    )
                                    y0 = S.vmul(x0, rstd_v, m32)
                                    y1 = S.vmul(x1, rstd_v, m32)
                                    o0 = S.vsub(
                                        S.vmul(y0, cos_v, m32),
                                        S.vmul(y1, sin_v, m32),
                                        m32,
                                    )
                                    o1 = S.vadd(
                                        S.vmul(y0, sin_v, m32),
                                        S.vmul(y1, cos_v, m32),
                                        m32,
                                    )
                                    S.vsts(
                                        q_out_ub[off],
                                        S.vcvt(o0, "bfloat16", m32),
                                        m32,
                                        "PK_B32",
                                    )
                                    S.vsts(
                                        q_out_ub[off + VL],
                                        S.vcvt(o1, "bfloat16", m32),
                                        m32,
                                        "PK_B32",
                                    )
                            T.copy(q_out_ub, Q_OUT[row, col0 : col0 + Q_CHUNK_ELEMS])
                        else:
                            T.copy(QKV[row, Q_SIZE : Q_SIZE + KV_SIZE], k_in_ub)
                            T.copy(
                                QKV[row, Q_SIZE + KV_SIZE : Q_SIZE + 2 * KV_SIZE], v_ub
                            )
                            T.copy(COS_SIN[pos, 0:D], cs_ub)
                            with T.SimdVF():
                                m32 = S.pset(32, "PAT_ALL")
                                one_v = S.vdup(T.float32(1.0), "float32", m32)
                                cos_v = (
                                    S.vcvt(S.vld(cs_ub[0], "UNPK_B16"), "float32", m32)
                                    if cs_is_bf16
                                    else S.vld(cs_ub[0])
                                )
                                sin_v = (
                                    S.vcvt(S.vld(cs_ub[VL], "UNPK_B16"), "float32", m32)
                                    if cs_is_bf16
                                    else S.vld(cs_ub[VL])
                                )
                                for h in T.serial(num_kv_heads):
                                    off = h * D
                                    x0 = S.vcvt(
                                        S.vld(k_in_ub[off], "UNPK_B16"), "float32", m32
                                    )
                                    x1 = S.vcvt(
                                        S.vld(k_in_ub[off + VL], "UNPK_B16"),
                                        "float32",
                                        m32,
                                    )
                                    sq = S.vcadd(
                                        S.vadd(
                                            S.vmul(x0, x0, m32),
                                            S.vmul(x1, x1, m32),
                                            m32,
                                        ),
                                        m32,
                                    )
                                    var_v = S.vadds(
                                        S.vmuls(sq, T.float32(INV_D), m32), eps_s, m32
                                    )
                                    rstd_v = S.vdupv(
                                        S.vdiv(
                                            one_v,
                                            S.vsqrt(var_v, m32, precision="ftz_true"),
                                            m32,
                                            precision="ftz_true",
                                        ),
                                        m32,
                                    )
                                    y0 = S.vmul(x0, rstd_v, m32)
                                    y1 = S.vmul(x1, rstd_v, m32)
                                    o0 = S.vsub(
                                        S.vmul(y0, cos_v, m32),
                                        S.vmul(y1, sin_v, m32),
                                        m32,
                                    )
                                    o1 = S.vadd(
                                        S.vmul(y0, sin_v, m32),
                                        S.vmul(y1, cos_v, m32),
                                        m32,
                                    )
                                    S.vsts(
                                        k_out_ub[off],
                                        S.vcvt(o0, "bfloat16", m32),
                                        m32,
                                        "PK_B32",
                                    )
                                    S.vsts(
                                        k_out_ub[off + VL],
                                        S.vcvt(o1, "bfloat16", m32),
                                        m32,
                                        "PK_B32",
                                    )
                            T.copy(k_out_ub, K_OUT[row, 0:KV_SIZE])
                            T.copy(v_ub, V_OUT[row, 0:KV_SIZE])

        return _compile_tl(main_rope_out, pass_cfg)

    @T.prim_func
    def main_nope_out(
        QKV: T.Tensor((R_dyn, qkv_cols), "bfloat16"),
        Q_OUT: T.Tensor((R_dyn, Q_SIZE), "bfloat16"),
        K_OUT: T.Tensor((R_dyn, KV_SIZE), "bfloat16"),
        V_OUT: T.Tensor((R_dyn, KV_SIZE), "bfloat16"),
        R_s: T.int32,
        eps_s: T.float32,
    ):
        with T.Kernel(num_aiv) as bx:
            q_in_ub = T.alloc_shared((Q_CHUNK_ELEMS,), "bfloat16")
            q_out_ub = T.alloc_shared((Q_CHUNK_ELEMS,), "bfloat16")
            k_in_ub = T.alloc_shared((KV_SIZE,), "bfloat16")
            k_out_ub = T.alloc_shared((KV_SIZE,), "bfloat16")
            v_ub = T.alloc_shared((KV_SIZE,), "bfloat16")

            total_tasks = R_s * TASKS_PER_ROW
            if bx < total_tasks:
                num_iters = (total_tasks - bx + num_aiv - 1) // num_aiv
                for it in T.Pipelined(num_iters, num_stages=2):
                    t_id = bx + it * num_aiv
                    row = t_id // TASKS_PER_ROW
                    chunk = t_id % TASKS_PER_ROW
                    if chunk < q_chunks:
                        col0 = chunk * Q_CHUNK_ELEMS
                        T.copy(QKV[row, col0 : col0 + Q_CHUNK_ELEMS], q_in_ub)
                        with T.SimdVF():
                            m32 = S.pset(32, "PAT_ALL")
                            one_v = S.vdup(T.float32(1.0), "float32", m32)
                            for h in T.serial(QH_CHUNK):
                                off = h * D
                                x0 = S.vcvt(
                                    S.vld(q_in_ub[off], "UNPK_B16"), "float32", m32
                                )
                                x1 = S.vcvt(
                                    S.vld(q_in_ub[off + VL], "UNPK_B16"),
                                    "float32",
                                    m32,
                                )
                                sq = S.vcadd(
                                    S.vadd(
                                        S.vmul(x0, x0, m32),
                                        S.vmul(x1, x1, m32),
                                        m32,
                                    ),
                                    m32,
                                )
                                var_v = S.vadds(
                                    S.vmuls(sq, T.float32(INV_D), m32), eps_s, m32
                                )
                                rstd_v = S.vdupv(
                                    S.vdiv(
                                        one_v,
                                        S.vsqrt(var_v, m32, precision="ftz_true"),
                                        m32,
                                        precision="ftz_true",
                                    ),
                                    m32,
                                )
                                S.vsts(
                                    q_out_ub[off],
                                    S.vcvt(S.vmul(x0, rstd_v, m32), "bfloat16", m32),
                                    m32,
                                    "PK_B32",
                                )
                                S.vsts(
                                    q_out_ub[off + VL],
                                    S.vcvt(S.vmul(x1, rstd_v, m32), "bfloat16", m32),
                                    m32,
                                    "PK_B32",
                                )
                        T.copy(q_out_ub, Q_OUT[row, col0 : col0 + Q_CHUNK_ELEMS])
                    else:
                        T.copy(QKV[row, Q_SIZE : Q_SIZE + KV_SIZE], k_in_ub)
                        T.copy(
                            QKV[row, Q_SIZE + KV_SIZE : Q_SIZE + 2 * KV_SIZE], v_ub
                        )
                        with T.SimdVF():
                            m32 = S.pset(32, "PAT_ALL")
                            one_v = S.vdup(T.float32(1.0), "float32", m32)
                            for h in T.serial(num_kv_heads):
                                off = h * D
                                x0 = S.vcvt(
                                    S.vld(k_in_ub[off], "UNPK_B16"), "float32", m32
                                )
                                x1 = S.vcvt(
                                    S.vld(k_in_ub[off + VL], "UNPK_B16"),
                                    "float32",
                                    m32,
                                )
                                sq = S.vcadd(
                                    S.vadd(
                                        S.vmul(x0, x0, m32),
                                        S.vmul(x1, x1, m32),
                                        m32,
                                    ),
                                    m32,
                                )
                                var_v = S.vadds(
                                    S.vmuls(sq, T.float32(INV_D), m32), eps_s, m32
                                )
                                rstd_v = S.vdupv(
                                    S.vdiv(
                                        one_v,
                                        S.vsqrt(var_v, m32, precision="ftz_true"),
                                        m32,
                                        precision="ftz_true",
                                    ),
                                    m32,
                                )
                                S.vsts(
                                    k_out_ub[off],
                                    S.vcvt(S.vmul(x0, rstd_v, m32), "bfloat16", m32),
                                    m32,
                                    "PK_B32",
                                )
                                S.vsts(
                                    k_out_ub[off + VL],
                                    S.vcvt(S.vmul(x1, rstd_v, m32), "bfloat16", m32),
                                    m32,
                                    "PK_B32",
                                )
                        T.copy(k_out_ub, K_OUT[row, 0:KV_SIZE])
                        T.copy(v_ub, V_OUT[row, 0:KV_SIZE])

    return _compile_tl(main_nope_out, pass_cfg)


def _torch_int_dtype_name(t: torch.Tensor) -> Optional[str]:
    if t.dtype == torch.int64:
        return "int64"
    if t.dtype == torch.int32:
        return "int32"
    return None


def fused_split_qkv_qknorm_rope_kvcache(
    qkv: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    kv_loc: torch.Tensor,
    positions: Optional[torch.Tensor] = None,
    cos_sin_cache: Optional[torch.Tensor] = None,
    q_chunks: Optional[int] = None,
) -> Optional[torch.Tensor]:
    """Fused QKV split + weightless QK-RMSNorm + optional NeoX RoPE + paged KV scatter."""
    if (
        not is_tilelang_ascend_available()
        or head_dim != _HEAD_DIM
        or not (0 < num_q_heads <= _MAX_Q_HEADS)
        or not (0 < num_kv_heads <= _MAX_KV_HEADS)
    ):
        return None
    if qkv.ndim != 2 or qkv.dtype != torch.bfloat16 or not qkv.is_contiguous():
        return None
    rows, qkv_cols = qkv.shape
    q_size = num_q_heads * head_dim
    kv_size = num_kv_heads * head_dim
    if rows == 0 or qkv_cols < q_size + 2 * kv_size:
        return None
    loc_dtype = _torch_int_dtype_name(kv_loc)
    if loc_dtype is None or not kv_loc.is_contiguous() or kv_loc.shape != (rows,):
        return None
    if (
        k_cache.dtype != torch.bfloat16
        or v_cache.dtype != torch.bfloat16
        or not k_cache.is_contiguous()
        or not v_cache.is_contiguous()
    ):
        return None
    use_rope = positions is not None and cos_sin_cache is not None
    pos_dtype = "int64"
    cs_dtype = "bfloat16"
    if use_rope:
        pos_flat = positions.reshape(-1)
        pos_dtype = _torch_int_dtype_name(pos_flat)
        cs_dtype = _torch_float_dtype_name(cos_sin_cache)
        if (
            pos_dtype is None
            or cs_dtype is None
            or not pos_flat.is_contiguous()
            or pos_flat.shape != (rows,)
            or cos_sin_cache.ndim != 2
            or cos_sin_cache.shape[1] != head_dim
            or not cos_sin_cache.is_contiguous()
        ):
            return None
    if q_chunks is None:
        q_chunks = _choose_q_chunks(num_q_heads)
    if num_q_heads % q_chunks != 0:
        return None

    num_aiv = _get_num_aiv(qkv)
    k_cache_2d = k_cache.view(-1, kv_size)
    v_cache_2d = v_cache.view(-1, kv_size)
    q_out = torch.empty((rows, q_size), dtype=torch.bfloat16, device=qkv.device)
    kernel = _compile_split_qkv_qknorm_rope_kvcache(
        num_aiv,
        qkv_cols,
        num_q_heads,
        num_kv_heads,
        use_rope,
        q_chunks,
        pos_dtype,
        loc_dtype,
        cs_dtype,
    )
    if use_rope:
        kernel(
            qkv,
            pos_flat,
            cos_sin_cache,
            kv_loc,
            q_out,
            k_cache_2d,
            v_cache_2d,
            rows,
            float(eps),
        )
    else:
        kernel(qkv, kv_loc, q_out, k_cache_2d, v_cache_2d, rows, float(eps))
    return q_out


def fused_split_qkv_qknorm_rope(
    qkv: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
    positions: Optional[torch.Tensor] = None,
    cos_sin_cache: Optional[torch.Tensor] = None,
    q_chunks: Optional[int] = None,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Fused QKV split + weightless QK-RMSNorm + optional NeoX RoPE -> (Q, K, V)."""
    if (
        not is_tilelang_ascend_available()
        or head_dim != _HEAD_DIM
        or not (0 < num_q_heads <= _MAX_Q_HEADS)
        or not (0 < num_kv_heads <= _MAX_KV_HEADS)
    ):
        return None
    if qkv.ndim != 2 or qkv.dtype != torch.bfloat16 or not qkv.is_contiguous():
        return None
    rows, qkv_cols = qkv.shape
    q_size = num_q_heads * head_dim
    kv_size = num_kv_heads * head_dim
    if rows == 0 or qkv_cols < q_size + 2 * kv_size:
        return None
    use_rope = positions is not None and cos_sin_cache is not None
    pos_dtype = "int64"
    cs_dtype = "bfloat16"
    if use_rope:
        pos_flat = positions.reshape(-1)
        pos_dtype = _torch_int_dtype_name(pos_flat)
        cs_dtype = _torch_float_dtype_name(cos_sin_cache)
        if (
            pos_dtype is None
            or cs_dtype is None
            or not pos_flat.is_contiguous()
            or pos_flat.shape != (rows,)
            or cos_sin_cache.ndim != 2
            or cos_sin_cache.shape[1] != head_dim
            or not cos_sin_cache.is_contiguous()
        ):
            return None
    if q_chunks is None:
        q_chunks = _choose_q_chunks(num_q_heads)
    if num_q_heads % q_chunks != 0:
        return None

    num_aiv = _get_num_aiv(qkv)
    q_out = torch.empty((rows, q_size), dtype=torch.bfloat16, device=qkv.device)
    k_out = torch.empty((rows, kv_size), dtype=torch.bfloat16, device=qkv.device)
    v_out = torch.empty((rows, kv_size), dtype=torch.bfloat16, device=qkv.device)
    kernel = _compile_split_qkv_qknorm_rope(
        num_aiv,
        qkv_cols,
        num_q_heads,
        num_kv_heads,
        use_rope,
        q_chunks,
        pos_dtype,
        cs_dtype,
    )
    if use_rope:
        kernel(qkv, pos_flat, cos_sin_cache, q_out, k_out, v_out, rows, float(eps))
    else:
        kernel(qkv, q_out, k_out, v_out, rows, float(eps))
    return q_out, k_out, v_out


@lru_cache(None)
def _compile_sigmoid_mul_mx_quant(
    num_aiv: int,
    hidden_dim: int,
    gate_stride: int,
    gate_offset: int,
    chunks: int,
):
    VL = _VL
    CHUNK = hidden_dim // chunks
    NVEC = CHUNK // VL
    NS = CHUNK // 32
    S_TOTAL = hidden_dim // 32

    pass_cfg = {"tl.enable_fast_math": True}
    R_dyn = T.dynamic("R")

    if CHUNK % 256 == 0:
        NVEC256 = CHUNK // 256
        NS_FULL = NS // 64
        NS_REM = NS % 64
        S_UB_LEN = ((NS + 63) // 64) * 64

        @T.prim_func
        def main_sig_mx_v2(
            X: T.Tensor((R_dyn, hidden_dim), "bfloat16"),
            G: T.Tensor((R_dyn, gate_stride), "bfloat16"),
            QX: T.Tensor((R_dyn, hidden_dim), "float8_e4m3fn"),
            XS: T.Tensor((R_dyn, S_TOTAL), "uint8"),
            R_s: T.int32,
        ):
            with T.Kernel(num_aiv) as bx:
                x_ub = T.alloc_shared((CHUNK,), "bfloat16")
                g_ub = T.alloc_shared((CHUNK,), "bfloat16")
                q_ub = T.alloc_shared((CHUNK,), "float8_e4m3fn")
                s_ub = T.alloc_shared((S_UB_LEN,), "uint8")
                s32_ub = T.alloc_shared((S_UB_LEN,), "int32")
                T.annotate_buffer_versions(
                    {x_ub: 2, g_ub: 2, q_ub: 2, s_ub: 2, s32_ub: 2}
                )

                total_tasks = R_s * chunks
                if bx < total_tasks:
                    num_iters = (total_tasks - bx + num_aiv - 1) // num_aiv
                    for it in T.Pipelined(num_iters, num_stages=2):
                        t_id = bx + it * num_aiv
                        row = t_id // chunks
                        ck = t_id % chunks
                        c0 = ck * CHUNK
                        s0 = ck * NS
                        T.copy(X[row, c0 : c0 + CHUNK], x_ub)
                        T.copy(
                            G[row, gate_offset + c0 : gate_offset + c0 + CHUNK],
                            g_ub,
                        )
                        with T.SimdVF():
                            m32 = S.pset(32, "PAT_ALL")
                            m16 = S.pset(16, "PAT_ALL")
                            m8 = S.pset(8, "PAT_ALL")
                            m32_vl8 = S.pset(32, "PAT_VL8")
                            one_v = S.vdup(T.float32(1.0), "float32", m32)
                            c254 = S.vdup(T.int32(254), "int32", m32)
                            idx_e2b = S.vshrs(S.vci(0, "int32"), T.int32(3), m32)
                            for k in T.serial(NVEC256):
                                off = k * 256
                                xe, xo = S.vld2(x_ub[off], "DINTLV_B16")
                                ge, go = S.vld2(g_ub[off], "DINTLV_B16")

                                g0 = S.vcvt(ge, "float32", m16, part=0)
                                g2 = S.vcvt(ge, "float32", m16, part=1)
                                g1 = S.vcvt(go, "float32", m16, part=0)
                                g3 = S.vcvt(go, "float32", m16, part=1)
                                y0 = S.vmul(
                                    S.vcvt(xe, "float32", m16, part=0),
                                    S.vdiv(
                                        one_v,
                                        S.vadd(
                                            one_v,
                                            S.vexp(
                                                S.vneg(g0, m32),
                                                m32,
                                                precision="ftz_true",
                                            ),
                                            m32,
                                        ),
                                        m32,
                                        precision="ftz_true",
                                    ),
                                    m32,
                                )
                                y1 = S.vmul(
                                    S.vcvt(xo, "float32", m16, part=0),
                                    S.vdiv(
                                        one_v,
                                        S.vadd(
                                            one_v,
                                            S.vexp(
                                                S.vneg(g1, m32),
                                                m32,
                                                precision="ftz_true",
                                            ),
                                            m32,
                                        ),
                                        m32,
                                        precision="ftz_true",
                                    ),
                                    m32,
                                )
                                y2 = S.vmul(
                                    S.vcvt(xe, "float32", m16, part=1),
                                    S.vdiv(
                                        one_v,
                                        S.vadd(
                                            one_v,
                                            S.vexp(
                                                S.vneg(g2, m32),
                                                m32,
                                                precision="ftz_true",
                                            ),
                                            m32,
                                        ),
                                        m32,
                                        precision="ftz_true",
                                    ),
                                    m32,
                                )
                                y3 = S.vmul(
                                    S.vcvt(xo, "float32", m16, part=1),
                                    S.vdiv(
                                        one_v,
                                        S.vadd(
                                            one_v,
                                            S.vexp(
                                                S.vneg(g3, m32),
                                                m32,
                                                precision="ftz_true",
                                            ),
                                            m32,
                                        ),
                                        m32,
                                        precision="ftz_true",
                                    ),
                                    m32,
                                )

                                am = S.vmax(
                                    S.vmax(S.vabs(y0, m32), S.vabs(y1, m32), m32),
                                    S.vmax(S.vabs(y2, m32), S.vabs(y3, m32), m32),
                                    m32,
                                )
                                gp_max = S.vcgmax(am, m32)
                                e8 = S.vmaxs(
                                    S.vadds(
                                        S.vshrs(
                                            T.reinterpret(gp_max, "int32x64"),
                                            T.int32(23),
                                            m32,
                                        ),
                                        T.int32(-8),
                                        m32,
                                    ),
                                    T.int32(0),
                                    m32,
                                )
                                S.vsts(s32_ub[8 * k], e8, m32_vl8, "NORM_B32")
                                inv8 = T.reinterpret(
                                    S.vshls(S.vsub(c254, e8, m32), T.int32(23), m32),
                                    "float32x64",
                                )
                                inv_v = S.vselr(inv8, idx_e2b)

                                s0_v = S.vmins(
                                    S.vmaxs(S.vmul(y0, inv_v, m32), T.float32(-448.0), m32),
                                    T.float32(448.0),
                                    m32,
                                )
                                s1_v = S.vmins(
                                    S.vmaxs(S.vmul(y1, inv_v, m32), T.float32(-448.0), m32),
                                    T.float32(448.0),
                                    m32,
                                )
                                s2_v = S.vmins(
                                    S.vmaxs(S.vmul(y2, inv_v, m32), T.float32(-448.0), m32),
                                    T.float32(448.0),
                                    m32,
                                )
                                s3_v = S.vmins(
                                    S.vmaxs(S.vmul(y3, inv_v, m32), T.float32(-448.0), m32),
                                    T.float32(448.0),
                                    m32,
                                )
                                p0 = S.vcvt(
                                    s0_v, "float8_e4m3fn", m32, round="ROUND_R", sat=True, part=0
                                )
                                p1 = S.vcvt(
                                    s1_v, "float8_e4m3fn", m32, round="ROUND_R", sat=True, part=1
                                )
                                p2 = S.vcvt(
                                    s2_v, "float8_e4m3fn", m32, round="ROUND_R", sat=True, part=2
                                )
                                p3 = S.vcvt(
                                    s3_v, "float8_e4m3fn", m32, round="ROUND_R", sat=True, part=3
                                )
                                q01 = S.vor(
                                    T.reinterpret(p0, "uint8x256"),
                                    T.reinterpret(p1, "uint8x256"),
                                    m8,
                                )
                                q23 = S.vor(
                                    T.reinterpret(p2, "uint8x256"),
                                    T.reinterpret(p3, "uint8x256"),
                                    m8,
                                )
                                q_all = S.vor(q01, q23, m8)
                                S.vsts(
                                    q_ub[off],
                                    T.reinterpret(q_all, "float8_e4m3fnx256"),
                                    m8,
                                    "NORM_B8",
                                )
                            S.mem_bar("VST_VLD")
                            for sj in T.serial(NS_FULL):
                                ev = S.vld(s32_ub[sj * 64])
                                S.vsts(
                                    s_ub[sj * 64],
                                    S.vcvt(ev, "uint8", m32, sat=True, part=0),
                                    m32,
                                    "PK4_B32",
                                )
                            if NS_REM > 0:
                                m32_rem = S.update_mask(T.int32(NS_REM), width=32)
                                ev = S.vld(s32_ub[NS_FULL * 64])
                                S.vsts(
                                    s_ub[NS_FULL * 64],
                                    S.vcvt(ev, "uint8", m32_rem, sat=True, part=0),
                                    m32_rem,
                                    "PK4_B32",
                                )
                        T.copy(q_ub, QX[row, c0 : c0 + CHUNK])
                        T.copy(s_ub[0:NS], XS[row, s0 : s0 + NS])

        return _compile_tl(main_sig_mx_v2, pass_cfg)

    @T.prim_func
    def main_sig_mx(
        X: T.Tensor((R_dyn, hidden_dim), "bfloat16"),
        G: T.Tensor((R_dyn, gate_stride), "bfloat16"),
        QX: T.Tensor((R_dyn, hidden_dim), "float8_e4m3fn"),
        XS: T.Tensor((R_dyn, S_TOTAL), "uint8"),
        R_s: T.int32,
    ):
        with T.Kernel(num_aiv) as bx:
            x_ub = T.alloc_shared((CHUNK,), "bfloat16")
            g_ub = T.alloc_shared((CHUNK,), "bfloat16")
            q_ub = T.alloc_shared((CHUNK,), "float8_e4m3fn")
            s_ub = T.alloc_shared((NS,), "uint8")

            total_tasks = R_s * chunks
            if bx < total_tasks:
                num_iters = (total_tasks - bx + num_aiv - 1) // num_aiv
                for it in T.Pipelined(num_iters, num_stages=2):
                    t_id = bx + it * num_aiv
                    row = t_id // chunks
                    ck = t_id % chunks
                    c0 = ck * CHUNK
                    s0 = ck * NS
                    T.copy(X[row, c0 : c0 + CHUNK], x_ub)
                    T.copy(
                        G[row, gate_offset + c0 : gate_offset + c0 + CHUNK], g_ub
                    )
                    with T.SimdVF():
                        m32 = S.pset(32, "PAT_ALL")
                        m_lo = S.pset(32, "PAT_VL32")
                        m_hi = S.pnot(m_lo, m32)
                        m8 = S.pset(8, "PAT_ALL")
                        one_v = S.vdup(T.float32(1.0), "float32", m32)
                        c254 = S.vdup(T.int32(254), "int32", m32)
                        for k in T.serial(NVEC):
                            off = k * VL
                            xv = S.vcvt(
                                S.vld(x_ub[off], "UNPK_B16"), "float32", m32
                            )
                            gv = S.vcvt(
                                S.vld(g_ub[off], "UNPK_B16"), "float32", m32
                            )
                            sig = S.vdiv(
                                one_v,
                                S.vadd(
                                    one_v,
                                    S.vexp(
                                        S.vneg(gv, m32),
                                        m32,
                                        precision="ftz_true",
                                    ),
                                    m32,
                                ),
                                m32,
                                precision="ftz_true",
                            )
                            yv = S.vmul(xv, sig, m32)
                            ay = S.vabs(yv, m32)
                            am0 = S.vcmax(ay, m_lo)
                            am1 = S.vcmax(ay, m_hi)
                            e0 = S.vmaxs(
                                S.vadds(
                                    S.vshrs(
                                        T.reinterpret(am0, "int32x64"),
                                        T.int32(23),
                                        m32,
                                    ),
                                    T.int32(-8),
                                    m32,
                                ),
                                T.int32(0),
                                m32,
                            )
                            e1 = S.vmaxs(
                                S.vadds(
                                    S.vshrs(
                                        T.reinterpret(am1, "int32x64"),
                                        T.int32(23),
                                        m32,
                                    ),
                                    T.int32(-8),
                                    m32,
                                ),
                                T.int32(0),
                                m32,
                            )
                            S.vsts(
                                s_ub[2 * k],
                                S.vcvt(e0, "uint8", m32, sat=True, part=0),
                                m8,
                                "ONEPT_B8",
                            )
                            S.vsts(
                                s_ub[2 * k + 1],
                                S.vcvt(e1, "uint8", m32, sat=True, part=0),
                                m8,
                                "ONEPT_B8",
                            )
                            e_pair = S.vsel(
                                S.vdupv(e0, m32), S.vdupv(e1, m32), m_lo
                            )
                            inv_s = T.reinterpret(
                                S.vshls(
                                    S.vsub(c254, e_pair, m32), T.int32(23), m32
                                ),
                                "float32x64",
                            )
                            ys = S.vmins(
                                S.vmaxs(
                                    S.vmul(yv, inv_s, m32),
                                    T.float32(-448.0),
                                    m32,
                                ),
                                T.float32(448.0),
                                m32,
                            )
                            qv = S.vcvt(
                                ys,
                                "float8_e4m3fn",
                                m32,
                                round="ROUND_R",
                                sat=True,
                                part=0,
                            )
                            S.vsts(q_ub[off], qv, m32, "PK4_B32")
                    T.copy(q_ub, QX[row, c0 : c0 + CHUNK])
                    T.copy(s_ub, XS[row, s0 : s0 + NS])

    return _compile_tl(main_sig_mx, pass_cfg)


def fused_sigmoid_mul_mx_quant(
    x: torch.Tensor,
    gate_src: torch.Tensor,
    gate_offset: int = 0,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Fused ``mx_quant(x * sigmoid(gate_src[:, gate_offset:gate_offset+D]))``."""
    if not is_tilelang_ascend_available():
        return None
    if (
        x.ndim != 2
        or gate_src.ndim != 2
        or x.dtype != torch.bfloat16
        or gate_src.dtype != torch.bfloat16
        or not x.is_contiguous()
        or not gate_src.is_contiguous()
    ):
        return None
    rows, hidden_dim = x.shape
    gate_stride = gate_src.shape[1]
    if (
        rows == 0
        or gate_src.shape[0] != rows
        or hidden_dim % 64 != 0
        or hidden_dim > _MAX_HIDDEN_DIM
        or gate_offset < 0
        or gate_offset + hidden_dim > gate_stride
    ):
        return None
    if rows <= 128 and hidden_dim >= 1024 and hidden_dim % 1024 == 0:
        chunks = 4
    elif hidden_dim >= 512 and hidden_dim % 512 == 0:
        chunks = 2
    elif hidden_dim >= 2048 and hidden_dim % 128 == 0:
        chunks = 2
    else:
        chunks = 1
    num_aiv = _get_num_aiv(x)
    qx = torch.empty((rows, hidden_dim), dtype=torch.float8_e4m3fn, device=x.device)
    xs = torch.empty((rows, hidden_dim // 32), dtype=torch.uint8, device=x.device)
    kernel = _compile_sigmoid_mul_mx_quant(
        num_aiv, hidden_dim, gate_stride, gate_offset, chunks
    )
    kernel(x, gate_src, qx, xs, rows)
    return qx, xs.view(rows, hidden_dim // 64, 2)


@lru_cache(None)
def _compile_postnorm_add_prenorm_mxquant(num_aiv: int, hidden_dim: int):
    VL = _VL
    NVEC = hidden_dim // VL
    NS = hidden_dim // 32
    INV_D = 1.0 / float(hidden_dim)
    NVEC_PAIR = (NVEC // 2) * 2

    pass_cfg = {"tl.enable_fast_math": True}
    R_dyn = T.dynamic("R")

    if hidden_dim % 256 == 0:
        NVEC256 = hidden_dim // 256
        NS_FULL = NS // 64
        NS_REM = NS % 64
        S_UB_LEN = ((NS + 63) // 64) * 64

        @T.prim_func
        def main_post_add_pre_mx_v2(
            DELTA: T.Tensor((R_dyn, hidden_dim), "bfloat16"),
            RES: T.Tensor((R_dyn, hidden_dim), "bfloat16"),
            W_POST: T.Tensor((hidden_dim,), "bfloat16"),
            W_PRE: T.Tensor((hidden_dim,), "bfloat16"),
            RES_OUT: T.Tensor((R_dyn, hidden_dim), "bfloat16"),
            QX: T.Tensor((R_dyn, hidden_dim), "float8_e4m3fn"),
            XS: T.Tensor((R_dyn, NS), "uint8"),
            R_s: T.int32,
            eps_post_s: T.float32,
            eps_pre_s: T.float32,
        ):
            with T.Kernel(num_aiv) as bx:
                d_ub = T.alloc_shared((hidden_dim,), "bfloat16")
                r_ub = T.alloc_shared((hidden_dim,), "bfloat16")
                wp_ub = T.alloc_shared((hidden_dim,), "bfloat16")
                wn_ub = T.alloc_shared((hidden_dim,), "bfloat16")
                ro_ub = T.alloc_shared((hidden_dim,), "bfloat16")
                q_ub = T.alloc_shared((hidden_dim,), "float8_e4m3fn")
                s_ub = T.alloc_shared((S_UB_LEN,), "uint8")
                s32_ub = T.alloc_shared((S_UB_LEN,), "int32")
                T.annotate_buffer_versions(
                    {
                        d_ub: 2,
                        r_ub: 2,
                        ro_ub: 2,
                        q_ub: 2,
                        s_ub: 2,
                        s32_ub: 2,
                    }
                )

                T.copy(W_POST[0:hidden_dim], wp_ub)
                T.copy(W_PRE[0:hidden_dim], wn_ub)

                if bx < R_s:
                    num_iters = (R_s - bx + num_aiv - 1) // num_aiv
                    for it in T.Pipelined(num_iters, num_stages=2):
                        row = bx + it * num_aiv
                        T.copy(DELTA[row, 0:hidden_dim], d_ub)
                        T.copy(RES[row, 0:hidden_dim], r_ub)
                        with T.SimdVF():
                            m32 = S.pset(32, "PAT_ALL")
                            m16 = S.pset(16, "PAT_ALL")
                            m8 = S.pset(8, "PAT_ALL")
                            m32_vl8 = S.pset(32, "PAT_VL8")
                            one_v = S.vdup(T.float32(1.0), "float32", m32)
                            c254 = S.vdup(T.int32(254), "int32", m32)
                            idx_e2b = S.vshrs(S.vci(0, "int32"), T.int32(3), m32)

                            # Pass 1: post-norm sum of squares (256 BF16 / iter via DINTLV_B16)
                            acc = S.alloc_local((4,), "float32")
                            acc[0] = S.vdup(T.float32(0.0), "float32", m32)
                            acc[1] = S.vdup(T.float32(0.0), "float32", m32)
                            acc[2] = S.vdup(T.float32(0.0), "float32", m32)
                            acc[3] = S.vdup(T.float32(0.0), "float32", m32)
                            for k in T.serial(NVEC256):
                                off = k * 256
                                de, do = S.vld2(d_ub[off], "DINTLV_B16")
                                x0 = S.vcvt(de, "float32", m16, part=0)
                                x2 = S.vcvt(de, "float32", m16, part=1)
                                x1 = S.vcvt(do, "float32", m16, part=0)
                                x3 = S.vcvt(do, "float32", m16, part=1)
                                S.vmula(acc[0], x0, x0, m32)
                                S.vmula(acc[1], x1, x1, m32)
                                S.vmula(acc[2], x2, x2, m32)
                                S.vmula(acc[3], x3, x3, m32)
                            sq_post = S.vcadd(
                                S.vadd(
                                    S.vadd(acc[0], acc[1], m32),
                                    S.vadd(acc[2], acc[3], m32),
                                    m32,
                                ),
                                m32,
                            )
                            rstd_post = S.vdupv(
                                S.vdiv(
                                    one_v,
                                    S.vsqrt(
                                        S.vadds(
                                            S.vmuls(sq_post, T.float32(INV_D), m32),
                                            eps_post_s,
                                            m32,
                                        ),
                                        m32,
                                        precision="ftz_true",
                                    ),
                                    m32,
                                    precision="ftz_true",
                                ),
                                m32,
                            )

                            # Pass 2: residual_out + inline BF16-rounded pre-norm sum-sq
                            # (eliminates Pass 3 UB reload + 1st VST_VLD barrier)
                            acc[0] = S.vdup(T.float32(0.0), "float32", m32)
                            acc[1] = S.vdup(T.float32(0.0), "float32", m32)
                            acc[2] = S.vdup(T.float32(0.0), "float32", m32)
                            acc[3] = S.vdup(T.float32(0.0), "float32", m32)
                            for k in T.serial(NVEC256):
                                off = k * 256
                                de, do = S.vld2(d_ub[off], "DINTLV_B16")
                                we, wo = S.vld2(wp_ub[off], "DINTLV_B16")
                                re, ro = S.vld2(r_ub[off], "DINTLV_B16")

                                rn0 = S.vadd(
                                    S.vcvt(re, "float32", m16, part=0),
                                    S.vmul(
                                        S.vmul(
                                            S.vcvt(de, "float32", m16, part=0),
                                            rstd_post,
                                            m32,
                                        ),
                                        S.vcvt(we, "float32", m16, part=0),
                                        m32,
                                    ),
                                    m32,
                                )
                                rn2 = S.vadd(
                                    S.vcvt(re, "float32", m16, part=1),
                                    S.vmul(
                                        S.vmul(
                                            S.vcvt(de, "float32", m16, part=1),
                                            rstd_post,
                                            m32,
                                        ),
                                        S.vcvt(we, "float32", m16, part=1),
                                        m32,
                                    ),
                                    m32,
                                )
                                rn1 = S.vadd(
                                    S.vcvt(ro, "float32", m16, part=0),
                                    S.vmul(
                                        S.vmul(
                                            S.vcvt(do, "float32", m16, part=0),
                                            rstd_post,
                                            m32,
                                        ),
                                        S.vcvt(wo, "float32", m16, part=0),
                                        m32,
                                    ),
                                    m32,
                                )
                                rn3 = S.vadd(
                                    S.vcvt(ro, "float32", m16, part=1),
                                    S.vmul(
                                        S.vmul(
                                            S.vcvt(do, "float32", m16, part=1),
                                            rstd_post,
                                            m32,
                                        ),
                                        S.vcvt(wo, "float32", m16, part=1),
                                        m32,
                                    ),
                                    m32,
                                )
                                bf_even = T.reinterpret(
                                    S.vor(
                                        T.reinterpret(
                                            S.vcvt(rn0, "bfloat16", m32, part=0),
                                            "uint16x128",
                                        ),
                                        T.reinterpret(
                                            S.vcvt(rn2, "bfloat16", m32, part=1),
                                            "uint16x128",
                                        ),
                                        m16,
                                    ),
                                    "bfloat16x128",
                                )
                                bf_odd = T.reinterpret(
                                    S.vor(
                                        T.reinterpret(
                                            S.vcvt(rn1, "bfloat16", m32, part=0),
                                            "uint16x128",
                                        ),
                                        T.reinterpret(
                                            S.vcvt(rn3, "bfloat16", m32, part=1),
                                            "uint16x128",
                                        ),
                                        m16,
                                    ),
                                    "bfloat16x128",
                                )
                                S.vst2(ro_ub[off], bf_even, bf_odd)

                                rq0 = S.vcvt(bf_even, "float32", m16, part=0)
                                rq2 = S.vcvt(bf_even, "float32", m16, part=1)
                                rq1 = S.vcvt(bf_odd, "float32", m16, part=0)
                                rq3 = S.vcvt(bf_odd, "float32", m16, part=1)
                                S.vmula(acc[0], rq0, rq0, m32)
                                S.vmula(acc[1], rq1, rq1, m32)
                                S.vmula(acc[2], rq2, rq2, m32)
                                S.vmula(acc[3], rq3, rq3, m32)

                            sq_pre = S.vcadd(
                                S.vadd(
                                    S.vadd(acc[0], acc[1], m32),
                                    S.vadd(acc[2], acc[3], m32),
                                    m32,
                                ),
                                m32,
                            )
                            rstd_pre = S.vdupv(
                                S.vdiv(
                                    one_v,
                                    S.vsqrt(
                                        S.vadds(
                                            S.vmuls(sq_pre, T.float32(INV_D), m32),
                                            eps_pre_s,
                                            m32,
                                        ),
                                        m32,
                                        precision="ftz_true",
                                    ),
                                    m32,
                                    precision="ftz_true",
                                ),
                                m32,
                            )

                            # Pass 3: pre-norm + 256-elem (8-group) MXFP8 quant via
                            # vcgmax + vselr + PART_P0..P3 + NORM_B8
                            S.mem_bar("VST_VLD")
                            for k in T.serial(NVEC256):
                                off = k * 256
                                re, ro = S.vld2(ro_ub[off], "DINTLV_B16")
                                we, wo = S.vld2(wn_ub[off], "DINTLV_B16")
                                y0 = S.vmul(
                                    S.vmul(
                                        S.vcvt(re, "float32", m16, part=0),
                                        rstd_pre,
                                        m32,
                                    ),
                                    S.vcvt(we, "float32", m16, part=0),
                                    m32,
                                )
                                y2 = S.vmul(
                                    S.vmul(
                                        S.vcvt(re, "float32", m16, part=1),
                                        rstd_pre,
                                        m32,
                                    ),
                                    S.vcvt(we, "float32", m16, part=1),
                                    m32,
                                )
                                y1 = S.vmul(
                                    S.vmul(
                                        S.vcvt(ro, "float32", m16, part=0),
                                        rstd_pre,
                                        m32,
                                    ),
                                    S.vcvt(wo, "float32", m16, part=0),
                                    m32,
                                )
                                y3 = S.vmul(
                                    S.vmul(
                                        S.vcvt(ro, "float32", m16, part=1),
                                        rstd_pre,
                                        m32,
                                    ),
                                    S.vcvt(wo, "float32", m16, part=1),
                                    m32,
                                )

                                am = S.vmax(
                                    S.vmax(S.vabs(y0, m32), S.vabs(y1, m32), m32),
                                    S.vmax(S.vabs(y2, m32), S.vabs(y3, m32), m32),
                                    m32,
                                )
                                gp_max = S.vcgmax(am, m32)
                                e8 = S.vmaxs(
                                    S.vadds(
                                        S.vshrs(
                                            T.reinterpret(gp_max, "int32x64"),
                                            T.int32(23),
                                            m32,
                                        ),
                                        T.int32(-8),
                                        m32,
                                    ),
                                    T.int32(0),
                                    m32,
                                )
                                S.vsts(s32_ub[8 * k], e8, m32_vl8, "NORM_B32")
                                inv8 = T.reinterpret(
                                    S.vshls(S.vsub(c254, e8, m32), T.int32(23), m32),
                                    "float32x64",
                                )
                                inv_v = S.vselr(inv8, idx_e2b)

                                s0_v = S.vmins(
                                    S.vmaxs(S.vmul(y0, inv_v, m32), T.float32(-448.0), m32),
                                    T.float32(448.0),
                                    m32,
                                )
                                s1_v = S.vmins(
                                    S.vmaxs(S.vmul(y1, inv_v, m32), T.float32(-448.0), m32),
                                    T.float32(448.0),
                                    m32,
                                )
                                s2_v = S.vmins(
                                    S.vmaxs(S.vmul(y2, inv_v, m32), T.float32(-448.0), m32),
                                    T.float32(448.0),
                                    m32,
                                )
                                s3_v = S.vmins(
                                    S.vmaxs(S.vmul(y3, inv_v, m32), T.float32(-448.0), m32),
                                    T.float32(448.0),
                                    m32,
                                )
                                p0 = S.vcvt(
                                    s0_v, "float8_e4m3fn", m32, round="ROUND_R", sat=True, part=0
                                )
                                p1 = S.vcvt(
                                    s1_v, "float8_e4m3fn", m32, round="ROUND_R", sat=True, part=1
                                )
                                p2 = S.vcvt(
                                    s2_v, "float8_e4m3fn", m32, round="ROUND_R", sat=True, part=2
                                )
                                p3 = S.vcvt(
                                    s3_v, "float8_e4m3fn", m32, round="ROUND_R", sat=True, part=3
                                )
                                q01 = S.vor(
                                    T.reinterpret(p0, "uint8x256"),
                                    T.reinterpret(p1, "uint8x256"),
                                    m8,
                                )
                                q23 = S.vor(
                                    T.reinterpret(p2, "uint8x256"),
                                    T.reinterpret(p3, "uint8x256"),
                                    m8,
                                )
                                q_all = S.vor(q01, q23, m8)
                                S.vsts(
                                    q_ub[off],
                                    T.reinterpret(q_all, "float8_e4m3fnx256"),
                                    m8,
                                    "NORM_B8",
                                )
                            S.mem_bar("VST_VLD")
                            for sj in T.serial(NS_FULL):
                                ev = S.vld(s32_ub[sj * 64])
                                S.vsts(
                                    s_ub[sj * 64],
                                    S.vcvt(ev, "uint8", m32, sat=True, part=0),
                                    m32,
                                    "PK4_B32",
                                )
                            if NS_REM > 0:
                                m32_rem = S.update_mask(T.int32(NS_REM), width=32)
                                ev = S.vld(s32_ub[NS_FULL * 64])
                                S.vsts(
                                    s_ub[NS_FULL * 64],
                                    S.vcvt(ev, "uint8", m32_rem, sat=True, part=0),
                                    m32_rem,
                                    "PK4_B32",
                                )
                        T.copy(ro_ub, RES_OUT[row, 0:hidden_dim])
                        T.copy(q_ub, QX[row, 0:hidden_dim])
                        T.copy(s_ub[0:NS], XS[row, 0:NS])

        return _compile_tl(main_post_add_pre_mx_v2, pass_cfg)

    @T.prim_func
    def main_post_add_pre_mx(
        DELTA: T.Tensor((R_dyn, hidden_dim), "bfloat16"),
        RES: T.Tensor((R_dyn, hidden_dim), "bfloat16"),
        W_POST: T.Tensor((hidden_dim,), "bfloat16"),
        W_PRE: T.Tensor((hidden_dim,), "bfloat16"),
        RES_OUT: T.Tensor((R_dyn, hidden_dim), "bfloat16"),
        QX: T.Tensor((R_dyn, hidden_dim), "float8_e4m3fn"),
        XS: T.Tensor((R_dyn, NS), "uint8"),
        R_s: T.int32,
        eps_post_s: T.float32,
        eps_pre_s: T.float32,
    ):
        with T.Kernel(num_aiv) as bx:
            d_ub = T.alloc_shared((hidden_dim,), "bfloat16")
            r_ub = T.alloc_shared((hidden_dim,), "bfloat16")
            wp_ub = T.alloc_shared((hidden_dim,), "bfloat16")
            wn_ub = T.alloc_shared((hidden_dim,), "bfloat16")
            ro_ub = T.alloc_shared((hidden_dim,), "bfloat16")
            q_ub = T.alloc_shared((hidden_dim,), "float8_e4m3fn")
            s_ub = T.alloc_shared((NS,), "uint8")

            T.copy(W_POST[0:hidden_dim], wp_ub)
            T.copy(W_PRE[0:hidden_dim], wn_ub)

            if bx < R_s:
                num_iters = (R_s - bx + num_aiv - 1) // num_aiv
                for it in T.Pipelined(num_iters, num_stages=2):
                    row = bx + it * num_aiv
                    T.copy(DELTA[row, 0:hidden_dim], d_ub)
                    T.copy(RES[row, 0:hidden_dim], r_ub)
                    with T.SimdVF():
                        m32 = S.pset(32, "PAT_ALL")
                        m_lo = S.pset(32, "PAT_VL32")
                        m_hi = S.pnot(m_lo, m32)
                        m8 = S.pset(8, "PAT_ALL")
                        one_v = S.vdup(T.float32(1.0), "float32", m32)
                        c254 = S.vdup(T.int32(254), "int32", m32)

                        acc = S.alloc_local((2,), "float32")
                        acc[0] = S.vdup(T.float32(0.0), "float32", m32)
                        acc[1] = S.vdup(T.float32(0.0), "float32", m32)
                        for k in T.serial(NVEC // 2):
                            x0 = S.vcvt(
                                S.vld(d_ub[(2 * k) * VL], "UNPK_B16"), "float32", m32
                            )
                            x1 = S.vcvt(
                                S.vld(d_ub[(2 * k + 1) * VL], "UNPK_B16"),
                                "float32",
                                m32,
                            )
                            S.vmula(acc[0], x0, x0, m32)
                            S.vmula(acc[1], x1, x1, m32)
                        if NVEC > NVEC_PAIR:
                            xt = S.vcvt(
                                S.vld(d_ub[NVEC_PAIR * VL], "UNPK_B16"),
                                "float32",
                                m32,
                            )
                            S.vmula(acc[0], xt, xt, m32)
                        sq_post = S.vcadd(S.vadd(acc[0], acc[1], m32), m32)
                        rstd_post = S.vdupv(
                            S.vdiv(
                                one_v,
                                S.vsqrt(
                                    S.vadds(
                                        S.vmuls(
                                            sq_post, T.float32(INV_D), m32
                                        ),
                                        eps_post_s,
                                        m32,
                                    ),
                                    m32,
                                    precision="ftz_true",
                                ),
                                m32,
                                precision="ftz_true",
                            ),
                            m32,
                        )

                        acc[0] = S.vdup(T.float32(0.0), "float32", m32)
                        acc[1] = S.vdup(T.float32(0.0), "float32", m32)
                        for k in T.serial(NVEC // 2):
                            off0 = (2 * k) * VL
                            off1 = (2 * k + 1) * VL
                            dx0 = S.vcvt(
                                S.vld(d_ub[off0], "UNPK_B16"), "float32", m32
                            )
                            wp0 = S.vcvt(
                                S.vld(wp_ub[off0], "UNPK_B16"), "float32", m32
                            )
                            rv0 = S.vcvt(
                                S.vld(r_ub[off0], "UNPK_B16"), "float32", m32
                            )
                            rn0 = S.vadd(
                                rv0,
                                S.vmul(S.vmul(dx0, rstd_post, m32), wp0, m32),
                                m32,
                            )
                            S.vsts(
                                ro_ub[off0],
                                S.vcvt(rn0, "bfloat16", m32),
                                m32,
                                "PK_B32",
                            )

                            dx1 = S.vcvt(
                                S.vld(d_ub[off1], "UNPK_B16"), "float32", m32
                            )
                            wp1 = S.vcvt(
                                S.vld(wp_ub[off1], "UNPK_B16"), "float32", m32
                            )
                            rv1 = S.vcvt(
                                S.vld(r_ub[off1], "UNPK_B16"), "float32", m32
                            )
                            rn1 = S.vadd(
                                rv1,
                                S.vmul(S.vmul(dx1, rstd_post, m32), wp1, m32),
                                m32,
                            )
                            S.vsts(
                                ro_ub[off1],
                                S.vcvt(rn1, "bfloat16", m32),
                                m32,
                                "PK_B32",
                            )
                        if NVEC > NVEC_PAIR:
                            offt = NVEC_PAIR * VL
                            dxt = S.vcvt(
                                S.vld(d_ub[offt], "UNPK_B16"), "float32", m32
                            )
                            wpt = S.vcvt(
                                S.vld(wp_ub[offt], "UNPK_B16"), "float32", m32
                            )
                            rvt = S.vcvt(
                                S.vld(r_ub[offt], "UNPK_B16"), "float32", m32
                            )
                            rnt = S.vadd(
                                rvt,
                                S.vmul(S.vmul(dxt, rstd_post, m32), wpt, m32),
                                m32,
                            )
                            S.vsts(
                                ro_ub[offt],
                                S.vcvt(rnt, "bfloat16", m32),
                                m32,
                                "PK_B32",
                            )
                        # Accumulate RMS denominator from the BF16-rounded
                        # residual stored in ro_ub so denominator and numerator
                        # share identical BF16-rounded values (matching unfused
                        # Add + RMSNorm parity).
                        S.mem_bar("VST_VLD")
                        for k in T.serial(NVEC // 2):
                            off0 = (2 * k) * VL
                            off1 = (2 * k + 1) * VL
                            rq0 = S.vcvt(
                                S.vld(ro_ub[off0], "UNPK_B16"), "float32", m32
                            )
                            rq1 = S.vcvt(
                                S.vld(ro_ub[off1], "UNPK_B16"), "float32", m32
                            )
                            S.vmula(acc[0], rq0, rq0, m32)
                            S.vmula(acc[1], rq1, rq1, m32)
                        if NVEC > NVEC_PAIR:
                            offt = NVEC_PAIR * VL
                            rqt = S.vcvt(
                                S.vld(ro_ub[offt], "UNPK_B16"), "float32", m32
                            )
                            S.vmula(acc[0], rqt, rqt, m32)
                        sq_pre = S.vcadd(S.vadd(acc[0], acc[1], m32), m32)
                        rstd_pre = S.vdupv(
                            S.vdiv(
                                one_v,
                                S.vsqrt(
                                    S.vadds(
                                        S.vmuls(
                                            sq_pre, T.float32(INV_D), m32
                                        ),
                                        eps_pre_s,
                                        m32,
                                    ),
                                    m32,
                                    precision="ftz_true",
                                ),
                                m32,
                                precision="ftz_true",
                            ),
                            m32,
                        )

                        for k in T.serial(NVEC):
                            off = k * VL
                            rn = S.vcvt(
                                S.vld(ro_ub[off], "UNPK_B16"), "float32", m32
                            )
                            wn = S.vcvt(
                                S.vld(wn_ub[off], "UNPK_B16"), "float32", m32
                            )
                            yv = S.vmul(S.vmul(rn, rstd_pre, m32), wn, m32)
                            ay = S.vabs(yv, m32)
                            am0 = S.vcmax(ay, m_lo)
                            am1 = S.vcmax(ay, m_hi)
                            e0 = S.vmaxs(
                                S.vadds(
                                    S.vshrs(
                                        T.reinterpret(am0, "int32x64"),
                                        T.int32(23),
                                        m32,
                                    ),
                                    T.int32(-8),
                                    m32,
                                ),
                                T.int32(0),
                                m32,
                            )
                            e1 = S.vmaxs(
                                S.vadds(
                                    S.vshrs(
                                        T.reinterpret(am1, "int32x64"),
                                        T.int32(23),
                                        m32,
                                    ),
                                    T.int32(-8),
                                    m32,
                                ),
                                T.int32(0),
                                m32,
                            )
                            S.vsts(
                                s_ub[2 * k],
                                S.vcvt(e0, "uint8", m32, sat=True, part=0),
                                m8,
                                "ONEPT_B8",
                            )
                            S.vsts(
                                s_ub[2 * k + 1],
                                S.vcvt(e1, "uint8", m32, sat=True, part=0),
                                m8,
                                "ONEPT_B8",
                            )
                            e_pair = S.vsel(
                                S.vdupv(e0, m32), S.vdupv(e1, m32), m_lo
                            )
                            inv_s = T.reinterpret(
                                S.vshls(
                                    S.vsub(c254, e_pair, m32), T.int32(23), m32
                                ),
                                "float32x64",
                            )
                            ys = S.vmins(
                                S.vmaxs(
                                    S.vmul(yv, inv_s, m32),
                                    T.float32(-448.0),
                                    m32,
                                ),
                                T.float32(448.0),
                                m32,
                            )
                            qv = S.vcvt(
                                ys,
                                "float8_e4m3fn",
                                m32,
                                round="ROUND_R",
                                sat=True,
                                part=0,
                            )
                            S.vsts(q_ub[off], qv, m32, "PK4_B32")
                    T.copy(ro_ub, RES_OUT[row, 0:hidden_dim])
                    T.copy(q_ub, QX[row, 0:hidden_dim])
                    T.copy(s_ub, XS[row, 0:NS])

    return _compile_tl(main_post_add_pre_mx, pass_cfg)


def fused_postnorm_add_prenorm_mxquant(
    delta: torch.Tensor,
    residual: torch.Tensor,
    w_post: torch.Tensor,
    w_pre: torch.Tensor,
    eps_post: float,
    eps_pre: float,
) -> Optional[Tuple[Tuple[torch.Tensor, torch.Tensor], torch.Tensor]]:
    """Fused ``res_new = res + rmsnorm(delta, w_post)`` + ``mx_quant(rmsnorm(res_new, w_pre))``."""
    if not is_tilelang_ascend_available():
        return None
    if (
        delta.ndim != 2
        or residual.ndim != 2
        or delta.shape != residual.shape
        or delta.dtype != torch.bfloat16
        or residual.dtype != torch.bfloat16
        or w_post.dtype != torch.bfloat16
        or w_pre.dtype != torch.bfloat16
        or not delta.is_contiguous()
        or not residual.is_contiguous()
        or not w_post.is_contiguous()
        or not w_pre.is_contiguous()
    ):
        return None
    rows, hidden_dim = delta.shape
    if (
        rows == 0
        or hidden_dim % 64 != 0
        or hidden_dim > _MAX_HIDDEN_DIM
        or w_post.shape != (hidden_dim,)
        or w_pre.shape != (hidden_dim,)
    ):
        return None
    num_aiv = _get_num_aiv(delta)
    res_out = torch.empty_like(residual)
    qx = torch.empty((rows, hidden_dim), dtype=torch.float8_e4m3fn, device=delta.device)
    xs = torch.empty((rows, hidden_dim // 32), dtype=torch.uint8, device=delta.device)
    kernel = _compile_postnorm_add_prenorm_mxquant(num_aiv, hidden_dim)
    kernel(
        delta,
        residual,
        w_post,
        w_pre,
        res_out,
        qx,
        xs,
        rows,
        float(eps_post),
        float(eps_pre),
    )
    return (qx, xs.view(rows, hidden_dim // 64, 2)), res_out


@lru_cache(None)
def _compile_dflash_grouped_conv(
    num_aiv: int,
    hidden_dim: int,
    group_size: int,
    block_size: int,
    chunks: int,
):
    VL = _VL
    G = hidden_dim // group_size
    CHUNK = hidden_dim // chunks
    G_CHUNK = CHUNK // group_size
    NVEC = CHUNK // VL
    G_UB_PAD = ((G_CHUNK + VL - 1) // VL) * VL
    SHIFT = int(math.log2(group_size))
    GROUPS_PER_VEC = VL // group_size
    VECS_PER_G_LOAD = VL // GROUPS_PER_VEC  # 16 for group_size=16
    FULL_LOADS = NVEC // VECS_PER_G_LOAD
    REM_VECS = NVEC % VECS_PER_G_LOAD

    pass_cfg = {"tl.enable_fast_math": True}
    R_dyn = T.dynamic("R")
    CORES_PER_CHUNK = num_aiv // chunks

    @T.prim_func
    def main_dflash_conv(
        H: T.Tensor((R_dyn, hidden_dim), "bfloat16"),
        COEF: T.Tensor((R_dyn, 4, G), "bfloat16"),
        BASE: T.Tensor((2, hidden_dim), "bfloat16"),
        OUT: T.Tensor((R_dyn, hidden_dim), "bfloat16"),
        R_s: T.int32,
        side_off_s: T.int32,
    ):
        with T.Kernel(num_aiv) as bx:
            x0_ub = T.alloc_shared((CHUNK,), "bfloat16")
            x1_ub = T.alloc_shared((CHUNK,), "bfloat16")
            b0_ub = T.alloc_shared((CHUNK,), "bfloat16")
            b1_ub = T.alloc_shared((CHUNK,), "bfloat16")
            d0_ub = T.alloc_shared((G_UB_PAD,), "bfloat16")
            d1_ub = T.alloc_shared((G_UB_PAD,), "bfloat16")
            o_ub = T.alloc_shared((CHUNK,), "bfloat16")

            # Pin each AIV core to a fixed chunk so BASE[0/1] is hoisted once outside the loop.
            ck = bx % chunks
            core_in_ck = bx // chunks
            c0 = ck * CHUNK
            g0 = ck * G_CHUNK
            T.copy(BASE[0, c0 : c0 + CHUNK], b0_ub)
            T.copy(BASE[1, c0 : c0 + CHUNK], b1_ub)

            if core_in_ck < R_s:
                num_iters = (R_s - core_in_ck + CORES_PER_CHUNK - 1) // CORES_PER_CHUNK
                for it in T.Pipelined(num_iters, num_stages=2):
                    row = core_in_ck + it * CORES_PER_CHUNK
                    pos_blk = row % block_size
                    T.copy(H[row, c0 : c0 + CHUNK], x0_ub)
                    T.copy(
                        COEF[row, side_off_s, g0 : g0 + G_CHUNK],
                        d0_ub[0:G_CHUNK],
                    )
                    if pos_blk >= 1:
                        T.copy(H[row - 1, c0 : c0 + CHUNK], x1_ub)
                        T.copy(
                            COEF[row, side_off_s + 1, g0 : g0 + G_CHUNK],
                            d1_ub[0:G_CHUNK],
                        )
                    with T.SimdVF():
                        m32 = S.pset(32, "PAT_ALL")
                        base_idx = S.vshrs(
                            S.vci(0, "int32"), T.int32(SHIFT), m32
                        )
                        if pos_blk >= 1:
                            for gl in T.serial(FULL_LOADS):
                                d0_v = S.vcvt(
                                    S.vld(d0_ub[gl * VL], "UNPK_B16"),
                                    "float32",
                                    m32,
                                )
                                d1_v = S.vcvt(
                                    S.vld(d1_ub[gl * VL], "UNPK_B16"),
                                    "float32",
                                    m32,
                                )
                                v_start = gl * VECS_PER_G_LOAD
                                for k in T.serial(VECS_PER_G_LOAD):
                                    idx = S.vadds(
                                        base_idx,
                                        T.int32(GROUPS_PER_VEC) * k,
                                        m32,
                                    )
                                    off = (v_start + k) * VL
                                    c0v = S.vadd(
                                        S.vcvt(
                                            S.vld(b0_ub[off], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        ),
                                        S.vselr(d0_v, idx),
                                        m32,
                                    )
                                    c1v = S.vadd(
                                        S.vcvt(
                                            S.vld(b1_ub[off], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        ),
                                        S.vselr(d1_v, idx),
                                        m32,
                                    )
                                    y = S.vadd(
                                        S.vmul(
                                            c0v,
                                            S.vcvt(
                                                S.vld(x0_ub[off], "UNPK_B16"),
                                                "float32",
                                                m32,
                                            ),
                                            m32,
                                        ),
                                        S.vmul(
                                            c1v,
                                            S.vcvt(
                                                S.vld(x1_ub[off], "UNPK_B16"),
                                                "float32",
                                                m32,
                                            ),
                                            m32,
                                        ),
                                        m32,
                                    )
                                    S.vsts(
                                        o_ub[off],
                                        S.vcvt(y, "bfloat16", m32),
                                        m32,
                                        "PK_B32",
                                    )
                            if REM_VECS > 0:
                                d0_vt = S.vcvt(
                                    S.vld(d0_ub[FULL_LOADS * VL], "UNPK_B16"),
                                    "float32",
                                    m32,
                                )
                                d1_vt = S.vcvt(
                                    S.vld(d1_ub[FULL_LOADS * VL], "UNPK_B16"),
                                    "float32",
                                    m32,
                                )
                                v_start_t = FULL_LOADS * VECS_PER_G_LOAD
                                for k in T.serial(REM_VECS):
                                    idx = S.vadds(
                                        base_idx,
                                        T.int32(GROUPS_PER_VEC) * k,
                                        m32,
                                    )
                                    off = (v_start_t + k) * VL
                                    c0v = S.vadd(
                                        S.vcvt(
                                            S.vld(b0_ub[off], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        ),
                                        S.vselr(d0_vt, idx),
                                        m32,
                                    )
                                    c1v = S.vadd(
                                        S.vcvt(
                                            S.vld(b1_ub[off], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        ),
                                        S.vselr(d1_vt, idx),
                                        m32,
                                    )
                                    y = S.vadd(
                                        S.vmul(
                                            c0v,
                                            S.vcvt(
                                                S.vld(x0_ub[off], "UNPK_B16"),
                                                "float32",
                                                m32,
                                            ),
                                            m32,
                                        ),
                                        S.vmul(
                                            c1v,
                                            S.vcvt(
                                                S.vld(x1_ub[off], "UNPK_B16"),
                                                "float32",
                                                m32,
                                            ),
                                            m32,
                                        ),
                                        m32,
                                    )
                                    S.vsts(
                                        o_ub[off],
                                        S.vcvt(y, "bfloat16", m32),
                                        m32,
                                        "PK_B32",
                                    )
                        else:
                            for gl in T.serial(FULL_LOADS):
                                d0_v = S.vcvt(
                                    S.vld(d0_ub[gl * VL], "UNPK_B16"),
                                    "float32",
                                    m32,
                                )
                                v_start = gl * VECS_PER_G_LOAD
                                for k in T.serial(VECS_PER_G_LOAD):
                                    idx = S.vadds(
                                        base_idx,
                                        T.int32(GROUPS_PER_VEC) * k,
                                        m32,
                                    )
                                    off = (v_start + k) * VL
                                    c0v = S.vadd(
                                        S.vcvt(
                                            S.vld(b0_ub[off], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        ),
                                        S.vselr(d0_v, idx),
                                        m32,
                                    )
                                    y = S.vmul(
                                        c0v,
                                        S.vcvt(
                                            S.vld(x0_ub[off], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        ),
                                        m32,
                                    )
                                    S.vsts(
                                        o_ub[off],
                                        S.vcvt(y, "bfloat16", m32),
                                        m32,
                                        "PK_B32",
                                    )
                            if REM_VECS > 0:
                                d0_vt = S.vcvt(
                                    S.vld(d0_ub[FULL_LOADS * VL], "UNPK_B16"),
                                    "float32",
                                    m32,
                                )
                                v_start_t = FULL_LOADS * VECS_PER_G_LOAD
                                for k in T.serial(REM_VECS):
                                    idx = S.vadds(
                                        base_idx,
                                        T.int32(GROUPS_PER_VEC) * k,
                                        m32,
                                    )
                                    off = (v_start_t + k) * VL
                                    c0v = S.vadd(
                                        S.vcvt(
                                            S.vld(b0_ub[off], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        ),
                                        S.vselr(d0_vt, idx),
                                        m32,
                                    )
                                    y = S.vmul(
                                        c0v,
                                        S.vcvt(
                                            S.vld(x0_ub[off], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        ),
                                        m32,
                                    )
                                    S.vsts(
                                        o_ub[off],
                                        S.vcvt(y, "bfloat16", m32),
                                        m32,
                                        "PK_B32",
                                    )
                    T.copy(o_ub, OUT[row, c0 : c0 + CHUNK])

    return _compile_tl(main_dflash_conv, pass_cfg)


def tilelang_dflash_grouped_conv(
    hidden_states: torch.Tensor,
    coef_all: torch.Tensor,
    base: torch.Tensor,
    side: int,
    block_size: int,
    group_size: int,
    taps: int,
) -> Optional[torch.Tensor]:
    """TileLang T.SimdVF 2-tap grouped conv reading contiguous ``coef_all [R, 4, G]``."""
    if not is_tilelang_ascend_available() or taps != 2:
        return None
    if group_size not in (8, 16, 32) or block_size <= 0:
        return None
    if (
        hidden_states.ndim != 2
        or hidden_states.dtype != torch.bfloat16
        or not hidden_states.is_contiguous()
        or coef_all.dtype != torch.bfloat16
        or not coef_all.is_contiguous()
        or base.dtype != torch.bfloat16
        or not base.is_contiguous()
    ):
        return None
    rows, hidden_dim = hidden_states.shape
    num_groups = hidden_dim // group_size
    if (
        rows == 0
        or hidden_dim > _MAX_HIDDEN_DIM
        or hidden_dim % group_size != 0
        or coef_all.shape != (rows, 4, num_groups)
        or base.shape != (2, hidden_dim)
    ):
        return None
    num_aiv = _get_num_aiv(hidden_states)
    chunks = 1 if rows >= 32 else 2
    if num_aiv % chunks != 0 or hidden_dim % (chunks * _VL) != 0:
        chunks = 1
        if hidden_dim % _VL != 0:
            return None
    out = torch.empty_like(hidden_states)
    kernel = _compile_dflash_grouped_conv(
        num_aiv, hidden_dim, group_size, block_size, chunks
    )
    kernel(hidden_states, coef_all, base, out, rows, int(side) * 2)
    return out


# ---------------------------------------------------------------------------
# OPT 6C: Fused Logits Post-Processing (Scale + Softcap -> FP32, BF16 ArgMax,
# and Single-Pass BF16 TopK-16)
# ---------------------------------------------------------------------------


@lru_cache(None)
def _compile_scale_softcap_to_fp32(
    num_aiv: int,
    v_pad: int,
    v_valid: int,
    tile: int = 4096,
    apply_scale: bool = False,
):
    VL = _VL
    FULL_TILES = v_valid // tile
    TAIL = v_valid % tile
    TILES_PER_ROW = FULL_TILES + (1 if TAIL > 0 else 0)
    TILE_VECS = tile // VL
    TAIL_VECS = TAIL // VL
    pass_cfg = {"tl.enable_fast_math": True}
    R_dyn = T.dynamic("R")

    @T.prim_func
    def main_scale_softcap_fp32(
        X: T.Tensor((R_dyn, v_pad), "bfloat16"),
        OUT: T.Tensor((R_dyn, v_valid), "float32"),
        R_s: T.int32,
        scale_s: T.float32,
        inv_cap_s: T.float32,
        cap_s: T.float32,
    ):
        with T.Kernel(num_aiv) as bx:
            x_ub = T.alloc_shared((tile,), "bfloat16")
            o_ub = T.alloc_shared((tile,), "float32")
            total_tasks = R_s * TILES_PER_ROW
            if bx < total_tasks:
                num_iters = (total_tasks - bx + num_aiv - 1) // num_aiv
                for it in T.Pipelined(num_iters, num_stages=2):
                    t_id = bx + it * num_aiv
                    row = t_id // TILES_PER_ROW
                    ti = t_id % TILES_PER_ROW
                    col0 = ti * tile
                    if ti < FULL_TILES:
                        T.copy(X[row, col0 : col0 + tile], x_ub)
                        with T.SimdVF():
                            m32 = S.pset(32, "PAT_ALL")
                            one_v = S.vdup(T.float32(1.0), "float32", m32)
                            for k in T.serial(TILE_VECS):
                                off = k * VL
                                xv_raw = S.vcvt(
                                    S.vld(x_ub[off], "UNPK_B16"), "float32", m32
                                )
                                xv = (
                                    S.vcvt(
                                        S.vcvt(
                                            S.vmuls(xv_raw, scale_s, m32),
                                            "bfloat16",
                                            m32,
                                            sat=False,
                                        ),
                                        "float32",
                                        m32,
                                    )
                                    if apply_scale
                                    else xv_raw
                                )
                                u = S.vmuls(xv, inv_cap_s, m32)
                                au = S.vabs(u, m32)
                                e = S.vexp(
                                    S.vmuls(au, T.float32(-2.0), m32),
                                    m32,
                                    precision="ftz_true",
                                )
                                ta = S.vsub(
                                    one_v,
                                    S.vdiv(
                                        S.vmuls(e, T.float32(2.0), m32),
                                        S.vadd(one_v, e, m32),
                                        m32,
                                        precision="ftz_true",
                                    ),
                                    m32,
                                )
                                t = S.vsel(
                                    ta,
                                    S.vneg(ta, m32),
                                    S.vcmps(u, T.float32(0.0), m32, "ge"),
                                )
                                S.vsts(
                                    o_ub[off],
                                    S.vmuls(t, cap_s, m32),
                                    m32,
                                    "NORM_B32",
                                )
                        T.copy(o_ub, OUT[row, col0 : col0 + tile])
                    elif TAIL > 0:
                        T.copy(X[row, col0 : col0 + TAIL], x_ub[0:TAIL])
                        with T.SimdVF():
                            m32 = S.pset(32, "PAT_ALL")
                            one_v = S.vdup(T.float32(1.0), "float32", m32)
                            for k in T.serial(TAIL_VECS):
                                off = k * VL
                                xv_raw = S.vcvt(
                                    S.vld(x_ub[off], "UNPK_B16"), "float32", m32
                                )
                                xv = (
                                    S.vcvt(
                                        S.vcvt(
                                            S.vmuls(xv_raw, scale_s, m32),
                                            "bfloat16",
                                            m32,
                                            sat=False,
                                        ),
                                        "float32",
                                        m32,
                                    )
                                    if apply_scale
                                    else xv_raw
                                )
                                u = S.vmuls(xv, inv_cap_s, m32)
                                au = S.vabs(u, m32)
                                e = S.vexp(
                                    S.vmuls(au, T.float32(-2.0), m32),
                                    m32,
                                    precision="ftz_true",
                                )
                                ta = S.vsub(
                                    one_v,
                                    S.vdiv(
                                        S.vmuls(e, T.float32(2.0), m32),
                                        S.vadd(one_v, e, m32),
                                        m32,
                                        precision="ftz_true",
                                    ),
                                    m32,
                                )
                                t = S.vsel(
                                    ta,
                                    S.vneg(ta, m32),
                                    S.vcmps(u, T.float32(0.0), m32, "ge"),
                                )
                                S.vsts(
                                    o_ub[off],
                                    S.vmuls(t, cap_s, m32),
                                    m32,
                                    "NORM_B32",
                                )
                        T.copy(o_ub[0:TAIL], OUT[row, col0 : col0 + TAIL])

    return _compile_tl(main_scale_softcap_fp32, pass_cfg)


def fused_scale_softcap_to_fp32(
    logits: torch.Tensor,
    valid_vocab: int,
    logit_scale: Optional[float],
    softcap: float,
    out: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Fused ``cap * tanh(bf16(logits[:, :valid_vocab].float() * scale).float() / cap) -> fp32``."""
    if not is_tilelang_ascend_available() or softcap <= 0:
        return None
    if logits.ndim != 2 or logits.dtype != torch.bfloat16 or not logits.is_contiguous():
        return None
    rows, v_pad = logits.shape
    if rows == 0 or valid_vocab <= 0 or valid_vocab > v_pad or valid_vocab % _VL != 0:
        return None
    if out is not None:
        if (
            out.shape != (rows, valid_vocab)
            or out.dtype != torch.float32
            or not out.is_contiguous()
            or out.device != logits.device
        ):
            return None
    else:
        out = torch.empty(
            (rows, valid_vocab), dtype=torch.float32, device=logits.device
        )
    scale = 1.0 if logit_scale is None else float(logit_scale)
    apply_scale = scale != 1.0
    cap = float(softcap)
    tile = 8192 if valid_vocab >= 8192 else (4096 if valid_vocab >= 4096 else _VL)
    num_aiv = _get_num_aiv(logits)
    kernel = _compile_scale_softcap_to_fp32(
        num_aiv, v_pad, valid_vocab, tile, apply_scale=apply_scale
    )
    kernel(logits, out, rows, scale, float(1.0 / cap), cap)
    return out


@lru_cache(None)
def _compile_bf16_argmax_fast(
    num_aiv: int,
    v_pad: int,
    v_valid: int,
    tile: int = 8192,
    use_softcap: bool = False,
    apply_scale: bool = False,
):
    VL = _VL
    FULL_TILES = v_valid // tile
    TAIL = v_valid % tile
    TILE_V256 = tile // 256
    TILE_REM64 = (tile % 256) // VL
    TAIL_V256 = TAIL // 256
    TAIL_REM64 = (TAIL % 256) // VL
    TILE_VECS = tile // VL
    TAIL_VECS = TAIL // VL
    NUM_TILES = FULL_TILES + (1 if TAIL > 0 else 0)
    pass_cfg = {"tl.enable_fast_math": True}
    R_dyn = T.dynamic("R")

    if use_softcap:

        @T.prim_func
        def main_argmax_softcap(
            X: T.Tensor((R_dyn, v_pad), "bfloat16"),
            OUT: T.Tensor((R_dyn,), "int32"),
            R_s: T.int32,
            scale_s: T.float32,
            inv_cap_s: T.float32,
            cap_s: T.float32,
        ):
            with T.Kernel(num_aiv) as bx:
                x_ub = T.alloc_shared((tile,), "bfloat16")
                tmax_ub = T.alloc_shared((8,), "float32")
                targ_ub = T.alloc_shared((8,), "int32")
                out_ub = T.alloc_shared((8,), "int32")
                T.annotate_buffer_versions({x_ub: 2})
                sat_thresh = T.float32(7.0) * cap_s
                if bx < R_s:
                    num_iters = (R_s - bx + num_aiv - 1) // num_aiv
                    for it in T.serial(num_iters):
                        row = bx + it * num_aiv
                        has_best = T.alloc_var("int32")
                        best_val = T.alloc_var("float32")
                        best_raw = T.alloc_var("float32")
                        best_idx = T.alloc_var("int32")
                        has_best = T.int32(0)
                        best_val = T.float32(-3.4e38)
                        best_raw = T.float32(-3.4e38)
                        best_idx = T.int32(0)
                        for ti in T.Pipelined(NUM_TILES, num_stages=2):
                            col0 = ti * tile
                            if ti < FULL_TILES:
                                T.copy(X[row, col0 : col0 + tile], x_ub)
                            else:
                                T.copy(X[row, col0 : col0 + TAIL], x_ub[0:TAIL])
                            with T.SimdVF():
                                m32 = S.pset(32, "PAT_ALL")
                                m16 = S.pset(16, "PAT_ALL")
                                neg_big = S.vdup(T.float32(-3.4e38), "float32", m32)
                                mv = S.alloc_local((4,), "float32")
                                mv[0] = neg_big
                                mv[1] = neg_big
                                mv[2] = neg_big
                                mv[3] = neg_big
                                if ti < FULL_TILES:
                                    for k in T.serial(TILE_V256):
                                        xe, xo = S.vld2(x_ub[k * 256], "DINTLV_B16")
                                        mv[0] = S.vmax(
                                            mv[0],
                                            S.vcvt(xe, "float32", m16, part=0),
                                            m32,
                                        )
                                        mv[2] = S.vmax(
                                            mv[2],
                                            S.vcvt(xe, "float32", m16, part=1),
                                            m32,
                                        )
                                        mv[1] = S.vmax(
                                            mv[1],
                                            S.vcvt(xo, "float32", m16, part=0),
                                            m32,
                                        )
                                        mv[3] = S.vmax(
                                            mv[3],
                                            S.vcvt(xo, "float32", m16, part=1),
                                            m32,
                                        )
                                    for kr in T.serial(TILE_REM64):
                                        xv = S.vcvt(
                                            S.vld(
                                                x_ub[TILE_V256 * 256 + kr * VL],
                                                "UNPK_B16",
                                            ),
                                            "float32",
                                            m32,
                                        )
                                        mv[0] = S.vmax(mv[0], xv, m32)
                                else:
                                    for k in T.serial(TAIL_V256):
                                        xe, xo = S.vld2(x_ub[k * 256], "DINTLV_B16")
                                        mv[0] = S.vmax(
                                            mv[0],
                                            S.vcvt(xe, "float32", m16, part=0),
                                            m32,
                                        )
                                        mv[2] = S.vmax(
                                            mv[2],
                                            S.vcvt(xe, "float32", m16, part=1),
                                            m32,
                                        )
                                        mv[1] = S.vmax(
                                            mv[1],
                                            S.vcvt(xo, "float32", m16, part=0),
                                            m32,
                                        )
                                        mv[3] = S.vmax(
                                            mv[3],
                                            S.vcvt(xo, "float32", m16, part=1),
                                            m32,
                                        )
                                    for kr in T.serial(TAIL_REM64):
                                        xv = S.vcvt(
                                            S.vld(
                                                x_ub[TAIL_V256 * 256 + kr * VL],
                                                "UNPK_B16",
                                            ),
                                            "float32",
                                            m32,
                                        )
                                        mv[0] = S.vmax(mv[0], xv, m32)
                                m_all = S.vmax(
                                    S.vmax(mv[0], mv[1], m32),
                                    S.vmax(mv[2], mv[3], m32),
                                    m32,
                                )
                                S.vsts(
                                    tmax_ub[0],
                                    S.vcmax(m_all, m32),
                                    m32,
                                    "ONEPT_B32",
                                )
                            tm_raw = tmax_ub[0]
                            if (not apply_scale) and (tm_raw < sat_thresh) and (best_raw < sat_thresh):
                                if (has_best == 0) or (tm_raw > best_raw):
                                    has_best = T.int32(1)
                                    best_raw = tm_raw
                                    with T.SimdVF():
                                        m32 = S.pset(32, "PAT_ALL")
                                        one_v = S.vdup(
                                            T.float32(1.0), "float32", m32
                                        )
                                        tm_v = S.vdup(tm_raw, "float32", m32)
                                        u = S.vmuls(tm_v, inv_cap_s, m32)
                                        au = S.vabs(u, m32)
                                        e = S.vexp(
                                            S.vmuls(au, T.float32(-2.0), m32),
                                            m32,
                                            precision="ftz_true",
                                        )
                                        ta = S.vsub(
                                            one_v,
                                            S.vdiv(
                                                S.vmuls(e, T.float32(2.0), m32),
                                                S.vadd(one_v, e, m32),
                                                m32,
                                                precision="ftz_true",
                                            ),
                                            m32,
                                        )
                                        t = S.vsel(
                                            ta,
                                            S.vneg(ta, m32),
                                            S.vcmps(
                                                u, T.float32(0.0), m32, "ge"
                                            ),
                                        )
                                        S.vsts(
                                            tmax_ub[1],
                                            S.vmuls(t, cap_s, m32),
                                            m32,
                                            "ONEPT_B32",
                                        )
                                        big_i = S.vdup(
                                            T.int32(2147483647), "int32", m32
                                        )
                                        bi = S.alloc_local((1,), "int32")
                                        ci = S.alloc_local((1,), "int32")
                                        bi[0] = big_i
                                        ci[0] = S.vci(col0, "int32")
                                        if ti < FULL_TILES:
                                            for k in T.serial(TILE_VECS):
                                                xv = S.vcvt(
                                                    S.vld(
                                                        x_ub[k * VL], "UNPK_B16"
                                                    ),
                                                    "float32",
                                                    m32,
                                                )
                                                eq = S.vcmp(
                                                    xv, tm_v, m32, "eq"
                                                )
                                                bi[0] = S.vmin(
                                                    bi[0],
                                                    S.vsel(ci[0], big_i, eq),
                                                    m32,
                                                )
                                                ci[0] = S.vadds(
                                                    ci[0], T.int32(VL), m32
                                                )
                                        else:
                                            for k in T.serial(TAIL_VECS):
                                                xv = S.vcvt(
                                                    S.vld(
                                                        x_ub[k * VL], "UNPK_B16"
                                                    ),
                                                    "float32",
                                                    m32,
                                                )
                                                eq = S.vcmp(
                                                    xv, tm_v, m32, "eq"
                                                )
                                                bi[0] = S.vmin(
                                                    bi[0],
                                                    S.vsel(ci[0], big_i, eq),
                                                    m32,
                                                )
                                                ci[0] = S.vadds(
                                                    ci[0], T.int32(VL), m32
                                                )
                                        S.vsts(
                                            targ_ub[0],
                                            S.vcmin(bi[0], m32),
                                            m32,
                                            "ONEPT_B32",
                                        )
                                    best_val = tmax_ub[1]
                                    cand_idx = targ_ub[0]
                                    best_idx = T.if_then_else(
                                        cand_idx < T.int32(v_valid),
                                        cand_idx,
                                        T.int32(col0),
                                    )
                            else:
                                with T.SimdVF():
                                    m32 = S.pset(32, "PAT_ALL")
                                    one_v = S.vdup(
                                        T.float32(1.0), "float32", m32
                                    )
                                    tm_raw_v = S.vdup(tm_raw, "float32", m32)
                                    tm_v = (
                                        S.vcvt(
                                            S.vcvt(
                                                S.vmuls(tm_raw_v, scale_s, m32),
                                                "bfloat16",
                                                m32,
                                                sat=False,
                                            ),
                                            "float32",
                                            m32,
                                        )
                                        if apply_scale
                                        else tm_raw_v
                                    )
                                    u = S.vmuls(tm_v, inv_cap_s, m32)
                                    au = S.vabs(u, m32)
                                    e = S.vexp(
                                        S.vmuls(au, T.float32(-2.0), m32),
                                        m32,
                                        precision="ftz_true",
                                    )
                                    ta = S.vsub(
                                        one_v,
                                        S.vdiv(
                                            S.vmuls(e, T.float32(2.0), m32),
                                            S.vadd(one_v, e, m32),
                                            m32,
                                            precision="ftz_true",
                                        ),
                                        m32,
                                    )
                                    t = S.vsel(
                                        ta,
                                        S.vneg(ta, m32),
                                        S.vcmps(u, T.float32(0.0), m32, "ge"),
                                    )
                                    S.vsts(
                                        tmax_ub[1],
                                        S.vmuls(t, cap_s, m32),
                                        m32,
                                        "ONEPT_B32",
                                    )
                                tm = tmax_ub[1]
                                if (has_best == 0) or (tm > best_val):
                                    has_best = T.int32(1)
                                    best_val = tm
                                    best_raw = tm_raw
                                    with T.SimdVF():
                                        m32 = S.pset(32, "PAT_ALL")
                                        one_v = S.vdup(
                                            T.float32(1.0), "float32", m32
                                        )
                                        tm_v = S.vdup(tm, "float32", m32)
                                        big_i = S.vdup(
                                            T.int32(2147483647), "int32", m32
                                        )
                                        bi = S.alloc_local((1,), "int32")
                                        ci = S.alloc_local((1,), "int32")
                                        bi[0] = big_i
                                        ci[0] = S.vci(col0, "int32")
                                        if ti < FULL_TILES:
                                            for k in T.serial(TILE_VECS):
                                                xv_raw = S.vcvt(
                                                    S.vld(
                                                        x_ub[k * VL], "UNPK_B16"
                                                    ),
                                                    "float32",
                                                    m32,
                                                )
                                                xv = (
                                                    S.vcvt(
                                                        S.vcvt(
                                                            S.vmuls(
                                                                xv_raw,
                                                                scale_s,
                                                                m32,
                                                            ),
                                                            "bfloat16",
                                                            m32,
                                                            sat=False,
                                                        ),
                                                        "float32",
                                                        m32,
                                                    )
                                                    if apply_scale
                                                    else xv_raw
                                                )
                                                u = S.vmuls(
                                                    xv, inv_cap_s, m32
                                                )
                                                au = S.vabs(u, m32)
                                                e = S.vexp(
                                                    S.vmuls(
                                                        au,
                                                        T.float32(-2.0),
                                                        m32,
                                                    ),
                                                    m32,
                                                    precision="ftz_true",
                                                )
                                                ta = S.vsub(
                                                    one_v,
                                                    S.vdiv(
                                                        S.vmuls(
                                                            e,
                                                            T.float32(2.0),
                                                            m32,
                                                        ),
                                                        S.vadd(one_v, e, m32),
                                                        m32,
                                                        precision="ftz_true",
                                                    ),
                                                    m32,
                                                )
                                                t = S.vsel(
                                                    ta,
                                                    S.vneg(ta, m32),
                                                    S.vcmps(
                                                        u,
                                                        T.float32(0.0),
                                                        m32,
                                                        "ge",
                                                    ),
                                                )
                                                fv = S.vmuls(t, cap_s, m32)
                                                eq = S.vcmp(
                                                    fv, tm_v, m32, "eq"
                                                )
                                                bi[0] = S.vmin(
                                                    bi[0],
                                                    S.vsel(ci[0], big_i, eq),
                                                    m32,
                                                )
                                                ci[0] = S.vadds(
                                                    ci[0], T.int32(VL), m32
                                                )
                                        else:
                                            for k in T.serial(TAIL_VECS):
                                                xv_raw = S.vcvt(
                                                    S.vld(
                                                        x_ub[k * VL], "UNPK_B16"
                                                    ),
                                                    "float32",
                                                    m32,
                                                )
                                                xv = (
                                                    S.vcvt(
                                                        S.vcvt(
                                                            S.vmuls(
                                                                xv_raw,
                                                                scale_s,
                                                                m32,
                                                            ),
                                                            "bfloat16",
                                                            m32,
                                                            sat=False,
                                                        ),
                                                        "float32",
                                                        m32,
                                                    )
                                                    if apply_scale
                                                    else xv_raw
                                                )
                                                u = S.vmuls(
                                                    xv, inv_cap_s, m32
                                                )
                                                au = S.vabs(u, m32)
                                                e = S.vexp(
                                                    S.vmuls(
                                                        au,
                                                        T.float32(-2.0),
                                                        m32,
                                                    ),
                                                    m32,
                                                    precision="ftz_true",
                                                )
                                                ta = S.vsub(
                                                    one_v,
                                                    S.vdiv(
                                                        S.vmuls(
                                                            e,
                                                            T.float32(2.0),
                                                            m32,
                                                        ),
                                                        S.vadd(one_v, e, m32),
                                                        m32,
                                                        precision="ftz_true",
                                                    ),
                                                    m32,
                                                )
                                                t = S.vsel(
                                                    ta,
                                                    S.vneg(ta, m32),
                                                    S.vcmps(
                                                        u,
                                                        T.float32(0.0),
                                                        m32,
                                                        "ge",
                                                    ),
                                                )
                                                fv = S.vmuls(t, cap_s, m32)
                                                eq = S.vcmp(
                                                    fv, tm_v, m32, "eq"
                                                )
                                                bi[0] = S.vmin(
                                                    bi[0],
                                                    S.vsel(ci[0], big_i, eq),
                                                    m32,
                                                )
                                                ci[0] = S.vadds(
                                                    ci[0], T.int32(VL), m32
                                                )
                                        S.vsts(
                                            targ_ub[0],
                                            S.vcmin(bi[0], m32),
                                            m32,
                                            "ONEPT_B32",
                                        )
                                    cand_idx = targ_ub[0]
                                    best_idx = T.if_then_else(
                                        cand_idx < T.int32(v_valid),
                                        cand_idx,
                                        T.int32(col0),
                                    )
                        out_ub[0] = best_idx
                        T.copy(out_ub[0:1], OUT[row : row + 1])

        return _compile_tl(main_argmax_softcap, pass_cfg)

    @T.prim_func
    def main_argmax_fast(
        X: T.Tensor((R_dyn, v_pad), "bfloat16"),
        OUT: T.Tensor((R_dyn,), "int32"),
        R_s: T.int32,
        scale_s: T.float32,
    ):
        with T.Kernel(num_aiv) as bx:
            x_ub = T.alloc_shared((tile,), "bfloat16")
            tmax_ub = T.alloc_shared((8,), "float32")
            targ_ub = T.alloc_shared((8,), "int32")
            out_ub = T.alloc_shared((8,), "int32")
            T.annotate_buffer_versions({x_ub: 2})
            if bx < R_s:
                num_iters = (R_s - bx + num_aiv - 1) // num_aiv
                for it in T.serial(num_iters):
                    row = bx + it * num_aiv
                    has_best = T.alloc_var("int32")
                    best_val = T.alloc_var("float32")
                    best_idx = T.alloc_var("int32")
                    has_best = T.int32(0)
                    best_val = T.float32(-3.4e38)
                    best_idx = T.int32(0)
                    for ti in T.Pipelined(NUM_TILES, num_stages=2):
                        col0 = ti * tile
                        if ti < FULL_TILES:
                            T.copy(X[row, col0 : col0 + tile], x_ub)
                        else:
                            T.copy(X[row, col0 : col0 + TAIL], x_ub[0:TAIL])
                        with T.SimdVF():
                            m32 = S.pset(32, "PAT_ALL")
                            m16 = S.pset(16, "PAT_ALL")
                            neg_big = S.vdup(T.float32(-3.4e38), "float32", m32)
                            mv = S.alloc_local((4,), "float32")
                            mv[0] = neg_big
                            mv[1] = neg_big
                            mv[2] = neg_big
                            mv[3] = neg_big
                            if ti < FULL_TILES:
                                for k in T.serial(TILE_V256):
                                    xe, xo = S.vld2(x_ub[k * 256], "DINTLV_B16")
                                    mv[0] = S.vmax(
                                        mv[0], S.vcvt(xe, "float32", m16, part=0), m32
                                    )
                                    mv[2] = S.vmax(
                                        mv[2], S.vcvt(xe, "float32", m16, part=1), m32
                                    )
                                    mv[1] = S.vmax(
                                        mv[1], S.vcvt(xo, "float32", m16, part=0), m32
                                    )
                                    mv[3] = S.vmax(
                                        mv[3], S.vcvt(xo, "float32", m16, part=1), m32
                                    )
                                for kr in T.serial(TILE_REM64):
                                    xv = S.vcvt(
                                        S.vld(
                                            x_ub[TILE_V256 * 256 + kr * VL],
                                            "UNPK_B16",
                                        ),
                                        "float32",
                                        m32,
                                    )
                                    mv[0] = S.vmax(mv[0], xv, m32)
                            else:
                                for k in T.serial(TAIL_V256):
                                    xe, xo = S.vld2(x_ub[k * 256], "DINTLV_B16")
                                    mv[0] = S.vmax(
                                        mv[0], S.vcvt(xe, "float32", m16, part=0), m32
                                    )
                                    mv[2] = S.vmax(
                                        mv[2], S.vcvt(xe, "float32", m16, part=1), m32
                                    )
                                    mv[1] = S.vmax(
                                        mv[1], S.vcvt(xo, "float32", m16, part=0), m32
                                    )
                                    mv[3] = S.vmax(
                                        mv[3], S.vcvt(xo, "float32", m16, part=1), m32
                                    )
                                for kr in T.serial(TAIL_REM64):
                                    xv = S.vcvt(
                                        S.vld(
                                            x_ub[TAIL_V256 * 256 + kr * VL],
                                            "UNPK_B16",
                                        ),
                                        "float32",
                                        m32,
                                    )
                                    mv[0] = S.vmax(mv[0], xv, m32)
                            m_all = S.vmax(
                                S.vmax(mv[0], mv[1], m32),
                                S.vmax(mv[2], mv[3], m32),
                                m32,
                            )
                            tm_raw = S.vcmax(m_all, m32)
                            tm_out = (
                                S.vcvt(
                                    S.vcvt(
                                        S.vmuls(S.vdupv(tm_raw, m32), scale_s, m32),
                                        "bfloat16",
                                        m32,
                                        sat=False,
                                    ),
                                    "float32",
                                    m32,
                                )
                                if apply_scale
                                else tm_raw
                            )
                            S.vsts(tmax_ub[0], tm_out, m32, "ONEPT_B32")
                        tm = tmax_ub[0]
                        if (has_best == 0) or (tm > best_val):
                            has_best = T.int32(1)
                            best_val = tm
                            with T.SimdVF():
                                m32 = S.pset(32, "PAT_ALL")
                                tm_v = S.vdup(tm, "float32", m32)
                                big_i = S.vdup(T.int32(2147483647), "int32", m32)
                                bi = S.alloc_local((1,), "int32")
                                ci = S.alloc_local((1,), "int32")
                                bi[0] = big_i
                                ci[0] = S.vci(col0, "int32")
                                if ti < FULL_TILES:
                                    for k in T.serial(TILE_VECS):
                                        xv_raw = S.vcvt(
                                            S.vld(x_ub[k * VL], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        )
                                        xv = (
                                            S.vcvt(
                                                S.vcvt(
                                                    S.vmuls(xv_raw, scale_s, m32),
                                                    "bfloat16",
                                                    m32,
                                                    sat=False,
                                                ),
                                                "float32",
                                                m32,
                                            )
                                            if apply_scale
                                            else xv_raw
                                        )
                                        eq = S.vcmp(xv, tm_v, m32, "eq")
                                        bi[0] = S.vmin(
                                            bi[0], S.vsel(ci[0], big_i, eq), m32
                                        )
                                        ci[0] = S.vadds(ci[0], T.int32(VL), m32)
                                else:
                                    for k in T.serial(TAIL_VECS):
                                        xv_raw = S.vcvt(
                                            S.vld(x_ub[k * VL], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        )
                                        xv = (
                                            S.vcvt(
                                                S.vcvt(
                                                    S.vmuls(xv_raw, scale_s, m32),
                                                    "bfloat16",
                                                    m32,
                                                    sat=False,
                                                ),
                                                "float32",
                                                m32,
                                            )
                                            if apply_scale
                                            else xv_raw
                                        )
                                        eq = S.vcmp(xv, tm_v, m32, "eq")
                                        bi[0] = S.vmin(
                                            bi[0], S.vsel(ci[0], big_i, eq), m32
                                        )
                                        ci[0] = S.vadds(ci[0], T.int32(VL), m32)
                                S.vsts(
                                    targ_ub[0],
                                    S.vcmin(bi[0], m32),
                                    m32,
                                    "ONEPT_B32",
                                )
                            cand_idx = targ_ub[0]
                            best_idx = T.if_then_else(
                                cand_idx < T.int32(v_valid),
                                cand_idx,
                                T.int32(col0),
                            )
                    out_ub[0] = best_idx
                    T.copy(out_ub[0:1], OUT[row : row + 1])

    return _compile_tl(main_argmax_fast, pass_cfg)


def fused_bf16_argmax(
    logits: torch.Tensor,
    valid_vocab: int,
    logit_scale: Optional[float] = None,
    softcap: Optional[float] = None,
) -> Optional[torch.Tensor]:
    """Direct BF16 row argmax over ``logits[:, :valid_vocab]`` returning int64 ``[R]``.

    Preserves BF16 rounding of ``apply_logit_scale`` when ``logit_scale`` is not
    ``None``/``1.0``. When ``softcap`` is positive, resolves ties over the exact
    FP32 ``cap * tanh(bf16(x * scale).float() / cap)`` values so saturated ties
    match materialized logits bit-for-bit.
    """
    if not is_tilelang_ascend_available():
        return None
    if logit_scale is not None and float(logit_scale) <= 0:
        return None
    if (
        logits.ndim != 2
        or logits.dtype != torch.bfloat16
        or not logits.is_contiguous()
    ):
        return None
    rows, v_pad = logits.shape
    if (
        rows == 0
        or valid_vocab <= 0
        or valid_vocab > v_pad
        or valid_vocab % _VL != 0
    ):
        return None
    tile = 8192 if valid_vocab >= 8192 else _VL
    num_aiv = _get_num_aiv(logits)
    out_i32 = torch.empty((rows,), dtype=torch.int32, device=logits.device)
    use_softcap = bool(softcap is not None and float(softcap) > 0)
    scale = 1.0 if logit_scale is None else float(logit_scale)
    apply_scale = scale != 1.0
    kernel = _compile_bf16_argmax_fast(
        num_aiv,
        v_pad,
        valid_vocab,
        tile,
        use_softcap=use_softcap,
        apply_scale=apply_scale,
    )
    if use_softcap:
        cap = float(softcap)
        kernel(logits, out_i32, rows, scale, float(1.0 / cap), cap)
    else:
        kernel(logits, out_i32, rows, scale)
    return out_i32.long()


@lru_cache(None)
def _compile_bf16_topk16(
    num_aiv: int,
    v_pad: int,
    v_valid: int,
    tile: int = 8192,
    k_top: int = 16,
):
    VL = _VL
    FULL_TILES = v_valid // tile
    TAIL = v_valid % tile
    TILE_V256 = tile // 256
    TILE_REM64 = (tile % 256) // VL
    TAIL_V256 = TAIL // 256
    TAIL_REM64 = (TAIL % 256) // VL
    TILE_VECS = tile // VL
    TAIL_VECS = TAIL // VL
    NUM_TILES = FULL_TILES + (1 if TAIL > 0 else 0)
    pass_cfg = {"tl.enable_fast_math": True}
    R_dyn = T.dynamic("R")

    @T.prim_func
    def main_topk16(
        X: T.Tensor((R_dyn, v_pad), "bfloat16"),
        OUT_V: T.Tensor((R_dyn, k_top), "bfloat16"),
        OUT_I: T.Tensor((R_dyn, k_top), "int32"),
        R_s: T.int32,
    ):
        with T.Kernel(num_aiv) as bx:
            x_ub = T.alloc_shared((tile,), "bfloat16")
            xf_ub = T.alloc_shared((tile,), "float32")
            top_v = T.alloc_shared((VL,), "float32")
            top_i = T.alloc_shared((k_top,), "int32")
            out_v_ub = T.alloc_shared((VL,), "bfloat16")
            tmax_ub = T.alloc_shared((8,), "float32")
            targ_ub = T.alloc_shared((8,), "int32")
            ngt_ub = T.alloc_shared((8,), "int32")
            T.annotate_buffer_versions({x_ub: 2})

            if bx < R_s:
                num_iters = (R_s - bx + num_aiv - 1) // num_aiv
                for it in T.serial(num_iters):
                    row = bx + it * num_aiv
                    for j in T.serial(k_top):
                        top_v[j] = T.float32(-3.4e38)
                        top_i[j] = T.int32(2147483647)
                    cur_min = T.alloc_var("float32")
                    min_slot = T.alloc_var("int32")
                    filled = T.alloc_var("int32")
                    cur_min = T.float32(-3.4e38)
                    min_slot = T.int32(0)
                    filled = T.int32(0)

                    for ti in T.Pipelined(NUM_TILES, num_stages=2):
                        col0 = ti * tile
                        if ti < FULL_TILES:
                            T.copy(X[row, col0 : col0 + tile], x_ub)
                        else:
                            T.copy(X[row, col0 : col0 + TAIL], x_ub[0:TAIL])

                        with T.SimdVF():
                            m32 = S.pset(32, "PAT_ALL")
                            m16 = S.pset(16, "PAT_ALL")
                            neg_big = S.vdup(T.float32(-3.4e38), "float32", m32)
                            mv = S.alloc_local((4,), "float32")
                            mv[0] = neg_big
                            mv[1] = neg_big
                            mv[2] = neg_big
                            mv[3] = neg_big
                            if ti < FULL_TILES:
                                for k in T.serial(TILE_V256):
                                    xe, xo = S.vld2(x_ub[k * 256], "DINTLV_B16")
                                    v0 = S.vcvt(xe, "float32", m16, part=0)
                                    v2 = S.vcvt(xe, "float32", m16, part=1)
                                    v1 = S.vcvt(xo, "float32", m16, part=0)
                                    v3 = S.vcvt(xo, "float32", m16, part=1)
                                    mv[0] = S.vmax(
                                        mv[0],
                                        S.vsel(v0, neg_big, S.vcmp(v0, v0, m32, "eq")),
                                        m32,
                                    )
                                    mv[1] = S.vmax(
                                        mv[1],
                                        S.vsel(v1, neg_big, S.vcmp(v1, v1, m32, "eq")),
                                        m32,
                                    )
                                    mv[2] = S.vmax(
                                        mv[2],
                                        S.vsel(v2, neg_big, S.vcmp(v2, v2, m32, "eq")),
                                        m32,
                                    )
                                    mv[3] = S.vmax(
                                        mv[3],
                                        S.vsel(v3, neg_big, S.vcmp(v3, v3, m32, "eq")),
                                        m32,
                                    )
                                for kr in T.serial(TILE_REM64):
                                    xv = S.vcvt(
                                        S.vld(
                                            x_ub[TILE_V256 * 256 + kr * VL],
                                            "UNPK_B16",
                                        ),
                                        "float32",
                                        m32,
                                    )
                                    mv[0] = S.vmax(
                                        mv[0],
                                        S.vsel(xv, neg_big, S.vcmp(xv, xv, m32, "eq")),
                                        m32,
                                    )
                            else:
                                for k in T.serial(TAIL_V256):
                                    xe, xo = S.vld2(x_ub[k * 256], "DINTLV_B16")
                                    v0 = S.vcvt(xe, "float32", m16, part=0)
                                    v2 = S.vcvt(xe, "float32", m16, part=1)
                                    v1 = S.vcvt(xo, "float32", m16, part=0)
                                    v3 = S.vcvt(xo, "float32", m16, part=1)
                                    mv[0] = S.vmax(
                                        mv[0],
                                        S.vsel(v0, neg_big, S.vcmp(v0, v0, m32, "eq")),
                                        m32,
                                    )
                                    mv[1] = S.vmax(
                                        mv[1],
                                        S.vsel(v1, neg_big, S.vcmp(v1, v1, m32, "eq")),
                                        m32,
                                    )
                                    mv[2] = S.vmax(
                                        mv[2],
                                        S.vsel(v2, neg_big, S.vcmp(v2, v2, m32, "eq")),
                                        m32,
                                    )
                                    mv[3] = S.vmax(
                                        mv[3],
                                        S.vsel(v3, neg_big, S.vcmp(v3, v3, m32, "eq")),
                                        m32,
                                    )
                                for kr in T.serial(TAIL_REM64):
                                    xv = S.vcvt(
                                        S.vld(
                                            x_ub[TAIL_V256 * 256 + kr * VL],
                                            "UNPK_B16",
                                        ),
                                        "float32",
                                        m32,
                                    )
                                    mv[0] = S.vmax(
                                        mv[0],
                                        S.vsel(xv, neg_big, S.vcmp(xv, xv, m32, "eq")),
                                        m32,
                                    )
                            m_all = S.vmax(
                                S.vmax(mv[0], mv[1], m32),
                                S.vmax(mv[2], mv[3], m32),
                                m32,
                            )
                            S.vsts(
                                tmax_ub[0], S.vcmax(m_all, m32), m32, "ONEPT_B32"
                            )

                        if tmax_ub[0] > cur_min:
                            cm_snap = cur_min
                            with T.SimdVF():
                                m32 = S.pset(32, "PAT_ALL")
                                neg_big = S.vdup(
                                    T.float32(-3.4e38), "float32", m32
                                )
                                cmin_v = S.vdup(cm_snap, "float32", m32)
                                one_i = S.vdup(T.int32(1), "int32", m32)
                                zero_i = S.vdup(T.int32(0), "int32", m32)
                                bv = S.alloc_local((1,), "float32")
                                bi = S.alloc_local((1,), "int32")
                                ci = S.alloc_local((1,), "int32")
                                cnt = S.alloc_local((1,), "int32")
                                bv[0] = neg_big
                                bi[0] = zero_i
                                ci[0] = S.vci(0, "int32")
                                cnt[0] = zero_i
                                if ti < FULL_TILES:
                                    for k in T.serial(TILE_VECS):
                                        off = k * VL
                                        xv_raw = S.vcvt(
                                            S.vld(x_ub[off], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        )
                                        ok = S.vcmp(xv_raw, xv_raw, m32, "eq")
                                        xv = S.vsel(xv_raw, neg_big, ok)
                                        S.vsts(xf_ub[off], xv, m32, "NORM_B32")
                                        gt = S.vcmp(xv, bv[0], m32, "gt")
                                        bv[0] = S.vsel(xv, bv[0], gt)
                                        bi[0] = S.vsel(ci[0], bi[0], gt)
                                        above = S.vcmp(xv, cmin_v, m32, "gt")
                                        cnt[0] = S.vadd(
                                            cnt[0],
                                            S.vsel(one_i, zero_i, above),
                                            m32,
                                        )
                                        ci[0] = S.vadds(ci[0], T.int32(VL), m32)
                                else:
                                    for k in T.serial(TAIL_VECS):
                                        off = k * VL
                                        xv_raw = S.vcvt(
                                            S.vld(x_ub[off], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        )
                                        ok = S.vcmp(xv_raw, xv_raw, m32, "eq")
                                        xv = S.vsel(xv_raw, neg_big, ok)
                                        S.vsts(xf_ub[off], xv, m32, "NORM_B32")
                                        gt = S.vcmp(xv, bv[0], m32, "gt")
                                        bv[0] = S.vsel(xv, bv[0], gt)
                                        bi[0] = S.vsel(ci[0], bi[0], gt)
                                        above = S.vcmp(xv, cmin_v, m32, "gt")
                                        cnt[0] = S.vadd(
                                            cnt[0],
                                            S.vsel(one_i, zero_i, above),
                                            m32,
                                        )
                                        ci[0] = S.vadds(ci[0], T.int32(VL), m32)
                                rmax_raw = S.vcmax(bv[0], m32)
                                rmax = S.vdupv(rmax_raw, m32)
                                is_mx = S.vcmp(bv[0], rmax, m32, "eq")
                                big_i = S.vdup(T.int32(2147483647), "int32", m32)
                                win = S.vcmin(S.vsel(bi[0], big_i, is_mx), m32)
                                S.vsts(tmax_ub[0], rmax_raw, m32, "ONEPT_B32")
                                S.vsts(targ_ub[0], win, m32, "ONEPT_B32")
                                S.vsts(
                                    ngt_ub[0], S.vcadd(cnt[0], m32), m32, "ONEPT_B32"
                                )

                            val1 = tmax_ub[0]
                            lidx1 = targ_ub[0]
                            n_gt = ngt_ub[0]
                            if top_i[min_slot] == T.int32(2147483647):
                                filled = filled + T.int32(1)
                            top_v[min_slot] = val1
                            top_i[min_slot] = col0 + lidx1
                            xf_ub[lidx1] = T.float32(-3.4e38)
                            nm_v = T.alloc_var("float32")
                            nm_i = T.alloc_var("int32")
                            nm_s = T.alloc_var("int32")
                            nm_v = T.float32(3.4e38)
                            nm_i = T.int32(-1)
                            nm_s = T.int32(0)
                            for j in T.serial(k_top):
                                vj = top_v[j]
                                ij = top_i[j]
                                better = T.if_then_else(
                                    vj < nm_v,
                                    1,
                                    T.if_then_else(
                                        vj == nm_v,
                                        T.if_then_else(ij > nm_i, 1, 0),
                                        0,
                                    ),
                                )
                                nm_v = T.if_then_else(better == 1, vj, nm_v)
                                nm_i = T.if_then_else(better == 1, ij, nm_i)
                                nm_s = T.if_then_else(better == 1, j, nm_s)
                            cur_min = nm_v
                            min_slot = nm_s

                            rem_steps = T.max(
                                T.int32(0), T.min(n_gt - 1, k_top - 1)
                            )
                            done = T.alloc_var("int32")
                            done = T.int32(0)
                            for _step in T.serial(rem_steps):
                                if done == 0:
                                    with T.SimdVF():
                                        m32 = S.pset(32, "PAT_ALL")
                                        bv = S.alloc_local((1,), "float32")
                                        bi = S.alloc_local((1,), "int32")
                                        ci = S.alloc_local((1,), "int32")
                                        bv[0] = S.vdup(
                                            T.float32(-3.4e38), "float32", m32
                                        )
                                        bi[0] = S.vdup(T.int32(0), "int32", m32)
                                        ci[0] = S.vci(0, "int32")
                                        if ti < FULL_TILES:
                                            for k in T.serial(TILE_VECS):
                                                xv = S.vld(xf_ub[k * VL])
                                                gt = S.vcmp(xv, bv[0], m32, "gt")
                                                bv[0] = S.vsel(xv, bv[0], gt)
                                                bi[0] = S.vsel(ci[0], bi[0], gt)
                                                ci[0] = S.vadds(
                                                    ci[0], T.int32(VL), m32
                                                )
                                        else:
                                            for k in T.serial(TAIL_VECS):
                                                xv = S.vld(xf_ub[k * VL])
                                                gt = S.vcmp(xv, bv[0], m32, "gt")
                                                bv[0] = S.vsel(xv, bv[0], gt)
                                                bi[0] = S.vsel(ci[0], bi[0], gt)
                                                ci[0] = S.vadds(
                                                    ci[0], T.int32(VL), m32
                                                )
                                        rmax_raw = S.vcmax(bv[0], m32)
                                        rmax = S.vdupv(rmax_raw, m32)
                                        is_mx = S.vcmp(bv[0], rmax, m32, "eq")
                                        big_i = S.vdup(
                                            T.int32(2147483647), "int32", m32
                                        )
                                        win = S.vcmin(
                                            S.vsel(bi[0], big_i, is_mx), m32
                                        )
                                        S.vsts(
                                            tmax_ub[0], rmax_raw, m32, "ONEPT_B32"
                                        )
                                        S.vsts(targ_ub[0], win, m32, "ONEPT_B32")
                                    val = tmax_ub[0]
                                    lidx = targ_ub[0]
                                    if val > cur_min:
                                        if top_i[min_slot] == T.int32(2147483647):
                                            filled = filled + T.int32(1)
                                        top_v[min_slot] = val
                                        top_i[min_slot] = col0 + lidx
                                        xf_ub[lidx] = T.float32(-3.4e38)
                                        nm_v = T.float32(3.4e38)
                                        nm_i = T.int32(-1)
                                        nm_s = T.int32(0)
                                        for j in T.serial(k_top):
                                            vj = top_v[j]
                                            ij = top_i[j]
                                            better = T.if_then_else(
                                                vj < nm_v,
                                                1,
                                                T.if_then_else(
                                                    vj == nm_v,
                                                    T.if_then_else(
                                                        ij > nm_i, 1, 0
                                                    ),
                                                    0,
                                                ),
                                            )
                                            nm_v = T.if_then_else(
                                                better == 1, vj, nm_v
                                            )
                                            nm_i = T.if_then_else(
                                                better == 1, ij, nm_i
                                            )
                                            nm_s = T.if_then_else(
                                                better == 1, j, nm_s
                                            )
                                        cur_min = nm_v
                                        min_slot = nm_s
                                    else:
                                        done = T.int32(1)

                    if filled < k_top:
                        # Row had fewer than k_top values > -3.4e38 (e.g. -inf
                        # or NaN entries). Backfill unfilled slots with the
                        # lowest unused valid indices in [0, VL) so every output
                        # index is distinct and guaranteed in [0, valid_vocab).
                        T.copy(X[row, 0:VL], x_ub[0:VL])
                        with T.SimdVF():
                            m32 = S.pset(32, "PAT_ALL")
                            # Replace NaNs with -inf so backfilled slots never
                            # inject NaN into downstream selector softmax/argmax.
                            neg_inf_v = S.vdiv(
                                S.vdup(T.float32(-1.0), "float32", m32),
                                S.vdup(T.float32(0.0), "float32", m32),
                                m32,
                            )
                            xv_raw = S.vcvt(
                                S.vld(x_ub[0], "UNPK_B16"), "float32", m32
                            )
                            ok = S.vcmp(xv_raw, xv_raw, m32, "eq")
                            S.vsts(
                                xf_ub[0],
                                S.vsel(xv_raw, neg_inf_v, ok),
                                m32,
                                "NORM_B32",
                            )
                        for cand in T.serial(VL):
                            if filled < k_top:
                                used = T.alloc_var("int32")
                                used = T.int32(0)
                                for j in T.serial(k_top):
                                    if top_i[j] == cand:
                                        used = T.int32(1)
                                if used == 0:
                                    slot = T.alloc_var("int32")
                                    slot = T.int32(0)
                                    for j in T.serial(k_top):
                                        if top_i[j] == T.int32(2147483647):
                                            slot = j
                                    top_v[slot] = xf_ub[cand]
                                    top_i[slot] = cand
                                    filled = filled + T.int32(1)

                    for i in T.serial(k_top):
                        for j in T.serial(k_top - 1):
                            if j >= i:
                                vi = top_v[i]
                                ii = top_i[i]
                                vn = top_v[j + 1]
                                in_ = top_i[j + 1]
                                swap = T.if_then_else(
                                    vn > vi,
                                    1,
                                    T.if_then_else(
                                        vn == vi,
                                        T.if_then_else(in_ < ii, 1, 0),
                                        0,
                                    ),
                                )
                                if swap == 1:
                                    top_v[i] = vn
                                    top_i[i] = in_
                                    top_v[j + 1] = vi
                                    top_i[j + 1] = ii

                    with T.SimdVF():
                        m32 = S.pset(32, "PAT_ALL")
                        S.vsts(
                            out_v_ub[0],
                            S.vcvt(S.vld(top_v[0]), "bfloat16", m32),
                            m32,
                            "PK_B32",
                        )
                    T.copy(out_v_ub[0:k_top], OUT_V[row, 0:k_top])
                    T.copy(top_i, OUT_I[row, 0:k_top])

    return _compile_tl(main_topk16, pass_cfg)


def fused_bf16_topk16(
    logits: torch.Tensor,
    k: int,
    valid_vocab: int,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Single-pass BF16 exact top-16 over ``logits[:, :valid_vocab]`` -> ``(vals_bf16, ids_int32)``."""
    if not is_tilelang_ascend_available() or k != 16:
        return None
    if (
        logits.ndim != 2
        or logits.dtype != torch.bfloat16
        or not logits.is_contiguous()
    ):
        return None
    rows, v_pad = logits.shape
    # Beats CANN TopKV2 by ~1.78x for R >= 24; for R < 24 CANN TopKV2 is faster.
    if (
        rows < 24
        or valid_vocab < k
        or valid_vocab > v_pad
        or valid_vocab % _VL != 0
    ):
        return None
    tile = 8192 if valid_vocab >= 8192 else (4096 if valid_vocab >= 4096 else _VL)
    num_aiv = _get_num_aiv(logits)
    out_v = torch.empty((rows, k), dtype=torch.bfloat16, device=logits.device)
    out_i = torch.empty((rows, k), dtype=torch.int32, device=logits.device)
    kernel = _compile_bf16_topk16(num_aiv, v_pad, valid_vocab, tile, k)
    kernel(logits, out_v, out_i, rows)
    return out_v, out_i


# ---------------------------------------------------------------------------
# OPT 6D: DFlash-2 Draft Fused Kernels
#   1. fused_draft_split_qkv_qknorm_rope (weighted QK-RMSNorm + NeoX RoPE)
#   2. fused_dflash_conv_finish_add_rmsnorm (grouped conv finish + add + RMSNorm)
# ---------------------------------------------------------------------------


@lru_cache(None)
def _compile_draft_split_qkv_qknorm_rope(
    num_aiv: int,
    qkv_cols: int,
    num_q_heads: int,
    num_kv_heads: int,
    q_chunks: int,
    pos_dtype: str,
    cs_dtype: str,
    w_dtype: str,
    use_kv_cache: bool = False,
    loc_dtype: str = "int64",
):
    D = _HEAD_DIM
    VL = _VL
    Q_SIZE = num_q_heads * D
    KV_SIZE = num_kv_heads * D
    QH_CHUNK = num_q_heads // q_chunks
    Q_CHUNK_ELEMS = QH_CHUNK * D
    TASKS_PER_ROW = q_chunks + 1
    INV_D = 1.0 / float(D)
    cs_is_bf16 = cs_dtype == "bfloat16"
    w_is_bf16 = w_dtype == "bfloat16"
    pass_cfg = {"tl.enable_fast_math": True}
    R_dyn = T.dynamic("R")
    MAX_POS_dyn = T.dynamic("MAX_POS")
    S_KV_dyn = T.dynamic("S_KV")

    if use_kv_cache:

        @T.prim_func
        def main_draft_qkv_rope_kvcache(
            QKV: T.Tensor((R_dyn, qkv_cols), "bfloat16"),
            POS: T.Tensor((R_dyn,), pos_dtype),
            COS_SIN: T.Tensor((MAX_POS_dyn, D), cs_dtype),
            W_Q: T.Tensor((D,), w_dtype),
            W_K: T.Tensor((D,), w_dtype),
            KV_LOC: T.Tensor((R_dyn,), loc_dtype),
            Q_OUT: T.Tensor((R_dyn, Q_SIZE), "bfloat16"),
            K_CACHE: T.Tensor((S_KV_dyn, KV_SIZE), "bfloat16"),
            V_CACHE: T.Tensor((S_KV_dyn, KV_SIZE), "bfloat16"),
            R_s: T.int32,
            eps_s: T.float32,
        ):
            with T.Kernel(num_aiv) as bx:
                q_in_ub = T.alloc_shared((Q_CHUNK_ELEMS,), "bfloat16")
                q_out_ub = T.alloc_shared((Q_CHUNK_ELEMS,), "bfloat16")
                k_in_ub = T.alloc_shared((KV_SIZE,), "bfloat16")
                k_out_ub = T.alloc_shared((KV_SIZE,), "bfloat16")
                v_ub = T.alloc_shared((KV_SIZE,), "bfloat16")
                cs_ub = T.alloc_shared((D,), cs_dtype)
                wq_ub = T.alloc_shared((D,), w_dtype)
                wk_ub = T.alloc_shared((D,), w_dtype)

                T.copy(W_Q[0:D], wq_ub)
                T.copy(W_K[0:D], wk_ub)

                total_tasks = R_s * TASKS_PER_ROW
                if bx < total_tasks:
                    num_iters = (total_tasks - bx + num_aiv - 1) // num_aiv
                    for it in T.Pipelined(num_iters, num_stages=2):
                        t_id = bx + it * num_aiv
                        row = t_id // TASKS_PER_ROW
                        chunk = t_id % TASKS_PER_ROW
                        pos = POS[row]
                        if chunk < q_chunks:
                            col0 = chunk * Q_CHUNK_ELEMS
                            T.copy(QKV[row, col0 : col0 + Q_CHUNK_ELEMS], q_in_ub)
                            T.copy(COS_SIN[pos, 0:D], cs_ub)
                            with T.SimdVF():
                                m32 = S.pset(32, "PAT_ALL")
                                one_v = S.vdup(T.float32(1.0), "float32", m32)
                                cos_v = (
                                    S.vcvt(S.vld(cs_ub[0], "UNPK_B16"), "float32", m32)
                                    if cs_is_bf16
                                    else S.vld(cs_ub[0])
                                )
                                sin_v = (
                                    S.vcvt(S.vld(cs_ub[VL], "UNPK_B16"), "float32", m32)
                                    if cs_is_bf16
                                    else S.vld(cs_ub[VL])
                                )
                                w0 = (
                                    S.vcvt(S.vld(wq_ub[0], "UNPK_B16"), "float32", m32)
                                    if w_is_bf16
                                    else S.vld(wq_ub[0])
                                )
                                w1 = (
                                    S.vcvt(S.vld(wq_ub[VL], "UNPK_B16"), "float32", m32)
                                    if w_is_bf16
                                    else S.vld(wq_ub[VL])
                                )
                                for h in T.serial(QH_CHUNK):
                                    off = h * D
                                    x0 = S.vcvt(
                                        S.vld(q_in_ub[off], "UNPK_B16"),
                                        "float32",
                                        m32,
                                    )
                                    x1 = S.vcvt(
                                        S.vld(q_in_ub[off + VL], "UNPK_B16"),
                                        "float32",
                                        m32,
                                    )
                                    sq = S.vcadd(
                                        S.vadd(
                                            S.vmul(x0, x0, m32),
                                            S.vmul(x1, x1, m32),
                                            m32,
                                        ),
                                        m32,
                                    )
                                    var_v = S.vadds(
                                        S.vmuls(sq, T.float32(INV_D), m32), eps_s, m32
                                    )
                                    rstd_v = S.vdupv(
                                        S.vdiv(
                                            one_v,
                                            S.vsqrt(var_v, m32, precision="ftz_true"),
                                            m32,
                                            precision="ftz_true",
                                        ),
                                        m32,
                                    )
                                    y0 = S.vmul(S.vmul(x0, rstd_v, m32), w0, m32)
                                    y1 = S.vmul(S.vmul(x1, rstd_v, m32), w1, m32)
                                    o0 = S.vsub(
                                        S.vmul(y0, cos_v, m32),
                                        S.vmul(y1, sin_v, m32),
                                        m32,
                                    )
                                    o1 = S.vadd(
                                        S.vmul(y0, sin_v, m32),
                                        S.vmul(y1, cos_v, m32),
                                        m32,
                                    )
                                    S.vsts(
                                        q_out_ub[off],
                                        S.vcvt(o0, "bfloat16", m32),
                                        m32,
                                        "PK_B32",
                                    )
                                    S.vsts(
                                        q_out_ub[off + VL],
                                        S.vcvt(o1, "bfloat16", m32),
                                        m32,
                                        "PK_B32",
                                    )
                            T.copy(q_out_ub, Q_OUT[row, col0 : col0 + Q_CHUNK_ELEMS])
                        else:
                            slot = KV_LOC[row]
                            if slot >= 0:
                                T.copy(QKV[row, Q_SIZE : Q_SIZE + KV_SIZE], k_in_ub)
                                T.copy(
                                    QKV[row, Q_SIZE + KV_SIZE : Q_SIZE + 2 * KV_SIZE],
                                    v_ub,
                                )
                                T.copy(COS_SIN[pos, 0:D], cs_ub)
                                with T.SimdVF():
                                    m32 = S.pset(32, "PAT_ALL")
                                    one_v = S.vdup(T.float32(1.0), "float32", m32)
                                    cos_v = (
                                        S.vcvt(
                                            S.vld(cs_ub[0], "UNPK_B16"), "float32", m32
                                        )
                                        if cs_is_bf16
                                        else S.vld(cs_ub[0])
                                    )
                                    sin_v = (
                                        S.vcvt(
                                            S.vld(cs_ub[VL], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        )
                                        if cs_is_bf16
                                        else S.vld(cs_ub[VL])
                                    )
                                    w0 = (
                                        S.vcvt(
                                            S.vld(wk_ub[0], "UNPK_B16"), "float32", m32
                                        )
                                        if w_is_bf16
                                        else S.vld(wk_ub[0])
                                    )
                                    w1 = (
                                        S.vcvt(
                                            S.vld(wk_ub[VL], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        )
                                        if w_is_bf16
                                        else S.vld(wk_ub[VL])
                                    )
                                    for h in T.serial(num_kv_heads):
                                        off = h * D
                                        x0 = S.vcvt(
                                            S.vld(k_in_ub[off], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        )
                                        x1 = S.vcvt(
                                            S.vld(k_in_ub[off + VL], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        )
                                        sq = S.vcadd(
                                            S.vadd(
                                                S.vmul(x0, x0, m32),
                                                S.vmul(x1, x1, m32),
                                                m32,
                                            ),
                                            m32,
                                        )
                                        var_v = S.vadds(
                                            S.vmuls(sq, T.float32(INV_D), m32),
                                            eps_s,
                                            m32,
                                        )
                                        rstd_v = S.vdupv(
                                            S.vdiv(
                                                one_v,
                                                S.vsqrt(
                                                    var_v, m32, precision="ftz_true"
                                                ),
                                                m32,
                                                precision="ftz_true",
                                            ),
                                            m32,
                                        )
                                        y0 = S.vmul(
                                            S.vmul(x0, rstd_v, m32), w0, m32
                                        )
                                        y1 = S.vmul(
                                            S.vmul(x1, rstd_v, m32), w1, m32
                                        )
                                        o0 = S.vsub(
                                            S.vmul(y0, cos_v, m32),
                                            S.vmul(y1, sin_v, m32),
                                            m32,
                                        )
                                        o1 = S.vadd(
                                            S.vmul(y0, sin_v, m32),
                                            S.vmul(y1, cos_v, m32),
                                            m32,
                                        )
                                        S.vsts(
                                            k_out_ub[off],
                                            S.vcvt(o0, "bfloat16", m32),
                                            m32,
                                            "PK_B32",
                                        )
                                        S.vsts(
                                            k_out_ub[off + VL],
                                            S.vcvt(o1, "bfloat16", m32),
                                            m32,
                                            "PK_B32",
                                        )
                                T.copy(k_out_ub, K_CACHE[slot, 0:KV_SIZE])
                                T.copy(v_ub, V_CACHE[slot, 0:KV_SIZE])

        return _compile_tl(main_draft_qkv_rope_kvcache, pass_cfg)

    @T.prim_func
    def main_draft_qkv_rope(
        QKV: T.Tensor((R_dyn, qkv_cols), "bfloat16"),
        POS: T.Tensor((R_dyn,), pos_dtype),
        COS_SIN: T.Tensor((MAX_POS_dyn, D), cs_dtype),
        W_Q: T.Tensor((D,), w_dtype),
        W_K: T.Tensor((D,), w_dtype),
        Q_OUT: T.Tensor((R_dyn, Q_SIZE), "bfloat16"),
        K_OUT: T.Tensor((R_dyn, KV_SIZE), "bfloat16"),
        V_OUT: T.Tensor((R_dyn, KV_SIZE), "bfloat16"),
        R_s: T.int32,
        eps_s: T.float32,
    ):
        with T.Kernel(num_aiv) as bx:
            q_in_ub = T.alloc_shared((Q_CHUNK_ELEMS,), "bfloat16")
            q_out_ub = T.alloc_shared((Q_CHUNK_ELEMS,), "bfloat16")
            k_in_ub = T.alloc_shared((KV_SIZE,), "bfloat16")
            k_out_ub = T.alloc_shared((KV_SIZE,), "bfloat16")
            v_ub = T.alloc_shared((KV_SIZE,), "bfloat16")
            cs_ub = T.alloc_shared((D,), cs_dtype)
            wq_ub = T.alloc_shared((D,), w_dtype)
            wk_ub = T.alloc_shared((D,), w_dtype)

            T.copy(W_Q[0:D], wq_ub)
            T.copy(W_K[0:D], wk_ub)

            total_tasks = R_s * TASKS_PER_ROW
            if bx < total_tasks:
                num_iters = (total_tasks - bx + num_aiv - 1) // num_aiv
                for it in T.Pipelined(num_iters, num_stages=2):
                    t_id = bx + it * num_aiv
                    row = t_id // TASKS_PER_ROW
                    chunk = t_id % TASKS_PER_ROW
                    pos = POS[row]
                    if chunk < q_chunks:
                        col0 = chunk * Q_CHUNK_ELEMS
                        T.copy(QKV[row, col0 : col0 + Q_CHUNK_ELEMS], q_in_ub)
                        T.copy(COS_SIN[pos, 0:D], cs_ub)
                        with T.SimdVF():
                            m32 = S.pset(32, "PAT_ALL")
                            one_v = S.vdup(T.float32(1.0), "float32", m32)
                            cos_v = (
                                S.vcvt(S.vld(cs_ub[0], "UNPK_B16"), "float32", m32)
                                if cs_is_bf16
                                else S.vld(cs_ub[0])
                            )
                            sin_v = (
                                S.vcvt(S.vld(cs_ub[VL], "UNPK_B16"), "float32", m32)
                                if cs_is_bf16
                                else S.vld(cs_ub[VL])
                            )
                            w0 = (
                                S.vcvt(S.vld(wq_ub[0], "UNPK_B16"), "float32", m32)
                                if w_is_bf16
                                else S.vld(wq_ub[0])
                            )
                            w1 = (
                                S.vcvt(S.vld(wq_ub[VL], "UNPK_B16"), "float32", m32)
                                if w_is_bf16
                                else S.vld(wq_ub[VL])
                            )
                            for h in T.serial(QH_CHUNK):
                                off = h * D
                                x0 = S.vcvt(
                                    S.vld(q_in_ub[off], "UNPK_B16"),
                                    "float32",
                                    m32,
                                )
                                x1 = S.vcvt(
                                    S.vld(q_in_ub[off + VL], "UNPK_B16"),
                                    "float32",
                                    m32,
                                )
                                sq = S.vcadd(
                                    S.vadd(
                                        S.vmul(x0, x0, m32),
                                        S.vmul(x1, x1, m32),
                                        m32,
                                    ),
                                    m32,
                                )
                                var_v = S.vadds(
                                    S.vmuls(sq, T.float32(INV_D), m32), eps_s, m32
                                )
                                rstd_v = S.vdupv(
                                    S.vdiv(
                                        one_v,
                                        S.vsqrt(var_v, m32, precision="ftz_true"),
                                        m32,
                                        precision="ftz_true",
                                    ),
                                    m32,
                                )
                                y0 = S.vmul(S.vmul(x0, rstd_v, m32), w0, m32)
                                y1 = S.vmul(S.vmul(x1, rstd_v, m32), w1, m32)
                                o0 = S.vsub(
                                    S.vmul(y0, cos_v, m32),
                                    S.vmul(y1, sin_v, m32),
                                    m32,
                                )
                                o1 = S.vadd(
                                    S.vmul(y0, sin_v, m32),
                                    S.vmul(y1, cos_v, m32),
                                    m32,
                                )
                                S.vsts(
                                    q_out_ub[off],
                                    S.vcvt(o0, "bfloat16", m32),
                                    m32,
                                    "PK_B32",
                                )
                                S.vsts(
                                    q_out_ub[off + VL],
                                    S.vcvt(o1, "bfloat16", m32),
                                    m32,
                                    "PK_B32",
                                )
                        T.copy(q_out_ub, Q_OUT[row, col0 : col0 + Q_CHUNK_ELEMS])
                    else:
                        T.copy(QKV[row, Q_SIZE : Q_SIZE + KV_SIZE], k_in_ub)
                        T.copy(
                            QKV[row, Q_SIZE + KV_SIZE : Q_SIZE + 2 * KV_SIZE],
                            v_ub,
                        )
                        T.copy(COS_SIN[pos, 0:D], cs_ub)
                        with T.SimdVF():
                            m32 = S.pset(32, "PAT_ALL")
                            one_v = S.vdup(T.float32(1.0), "float32", m32)
                            cos_v = (
                                S.vcvt(S.vld(cs_ub[0], "UNPK_B16"), "float32", m32)
                                if cs_is_bf16
                                else S.vld(cs_ub[0])
                            )
                            sin_v = (
                                S.vcvt(S.vld(cs_ub[VL], "UNPK_B16"), "float32", m32)
                                if cs_is_bf16
                                else S.vld(cs_ub[VL])
                            )
                            w0 = (
                                S.vcvt(S.vld(wk_ub[0], "UNPK_B16"), "float32", m32)
                                if w_is_bf16
                                else S.vld(wk_ub[0])
                            )
                            w1 = (
                                S.vcvt(S.vld(wk_ub[VL], "UNPK_B16"), "float32", m32)
                                if w_is_bf16
                                else S.vld(wk_ub[VL])
                            )
                            for h in T.serial(num_kv_heads):
                                off = h * D
                                x0 = S.vcvt(
                                    S.vld(k_in_ub[off], "UNPK_B16"),
                                    "float32",
                                    m32,
                                )
                                x1 = S.vcvt(
                                    S.vld(k_in_ub[off + VL], "UNPK_B16"),
                                    "float32",
                                    m32,
                                )
                                sq = S.vcadd(
                                    S.vadd(
                                        S.vmul(x0, x0, m32),
                                        S.vmul(x1, x1, m32),
                                        m32,
                                    ),
                                    m32,
                                )
                                var_v = S.vadds(
                                    S.vmuls(sq, T.float32(INV_D), m32), eps_s, m32
                                )
                                rstd_v = S.vdupv(
                                    S.vdiv(
                                        one_v,
                                        S.vsqrt(var_v, m32, precision="ftz_true"),
                                        m32,
                                        precision="ftz_true",
                                    ),
                                    m32,
                                )
                                y0 = S.vmul(S.vmul(x0, rstd_v, m32), w0, m32)
                                y1 = S.vmul(S.vmul(x1, rstd_v, m32), w1, m32)
                                o0 = S.vsub(
                                    S.vmul(y0, cos_v, m32),
                                    S.vmul(y1, sin_v, m32),
                                    m32,
                                )
                                o1 = S.vadd(
                                    S.vmul(y0, sin_v, m32),
                                    S.vmul(y1, cos_v, m32),
                                    m32,
                                )
                                S.vsts(
                                    k_out_ub[off],
                                    S.vcvt(o0, "bfloat16", m32),
                                    m32,
                                    "PK_B32",
                                )
                                S.vsts(
                                    k_out_ub[off + VL],
                                    S.vcvt(o1, "bfloat16", m32),
                                    m32,
                                    "PK_B32",
                                )
                        T.copy(k_out_ub, K_OUT[row, 0:KV_SIZE])
                        T.copy(v_ub, V_OUT[row, 0:KV_SIZE])

    return _compile_tl(main_draft_qkv_rope, pass_cfg)


def fused_draft_split_qkv_qknorm_rope(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Fused draft QKV split + weighted QK-RMSNorm + NeoX RoPE -> ``(Q, K, V)``."""
    if (
        not is_tilelang_ascend_available()
        or head_dim != _HEAD_DIM
        or not (0 < num_q_heads <= _MAX_Q_HEADS)
        or not (0 < num_kv_heads <= _MAX_KV_HEADS)
    ):
        return None
    if qkv.ndim != 2 or qkv.dtype != torch.bfloat16 or not qkv.is_contiguous():
        return None
    rows, qkv_cols = qkv.shape
    q_size = num_q_heads * head_dim
    kv_size = num_kv_heads * head_dim
    if rows == 0 or qkv_cols < q_size + 2 * kv_size:
        return None
    pos_flat = positions.reshape(-1)
    pos_dtype = _torch_int_dtype_name(pos_flat)
    cs_dtype = _torch_float_dtype_name(cos_sin_cache)
    wq_dtype = _torch_float_dtype_name(q_weight)
    wk_dtype = _torch_float_dtype_name(k_weight)
    if (
        pos_dtype is None
        or cs_dtype is None
        or wq_dtype is None
        or wk_dtype is None
        or wq_dtype != wk_dtype
        or not pos_flat.is_contiguous()
        or pos_flat.shape != (rows,)
        or cos_sin_cache.ndim != 2
        or cos_sin_cache.shape[1] != head_dim
        or not cos_sin_cache.is_contiguous()
        or q_weight.shape != (head_dim,)
        or k_weight.shape != (head_dim,)
        or not q_weight.is_contiguous()
        or not k_weight.is_contiguous()
    ):
        return None
    q_chunks = _choose_q_chunks(num_q_heads)
    if num_q_heads % q_chunks != 0:
        return None
    num_aiv = _get_num_aiv(qkv)
    q_out = torch.empty((rows, q_size), dtype=torch.bfloat16, device=qkv.device)
    k_out = torch.empty((rows, kv_size), dtype=torch.bfloat16, device=qkv.device)
    v_out = torch.empty((rows, kv_size), dtype=torch.bfloat16, device=qkv.device)
    kernel = _compile_draft_split_qkv_qknorm_rope(
        num_aiv,
        qkv_cols,
        num_q_heads,
        num_kv_heads,
        q_chunks,
        pos_dtype,
        cs_dtype,
        wq_dtype,
    )
    kernel(
        qkv,
        pos_flat,
        cos_sin_cache,
        q_weight,
        k_weight,
        q_out,
        k_out,
        v_out,
        rows,
        float(eps),
    )
    return q_out, k_out, v_out


def fused_draft_split_qkv_qknorm_rope_kvcache(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    kv_loc: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
) -> Optional[torch.Tensor]:
    """Fused draft QKV split + weighted QK-RMSNorm + NeoX RoPE + direct KV cache scatter."""
    if (
        not is_tilelang_ascend_available()
        or head_dim != _HEAD_DIM
        or not (0 < num_q_heads <= _MAX_Q_HEADS)
        or not (0 < num_kv_heads <= _MAX_KV_HEADS)
    ):
        return None
    if qkv.ndim != 2 or qkv.dtype != torch.bfloat16 or not qkv.is_contiguous():
        return None
    rows, qkv_cols = qkv.shape
    q_size = num_q_heads * head_dim
    kv_size = num_kv_heads * head_dim
    if rows == 0 or qkv_cols < q_size + 2 * kv_size:
        return None
    pos_flat = positions.reshape(-1)
    loc_flat = kv_loc.reshape(-1)
    pos_dtype = _torch_int_dtype_name(pos_flat)
    loc_dtype = _torch_int_dtype_name(loc_flat)
    cs_dtype = _torch_float_dtype_name(cos_sin_cache)
    wq_dtype = _torch_float_dtype_name(q_weight)
    wk_dtype = _torch_float_dtype_name(k_weight)
    if (
        pos_dtype is None
        or loc_dtype is None
        or cs_dtype is None
        or wq_dtype is None
        or wk_dtype is None
        or wq_dtype != wk_dtype
        or not pos_flat.is_contiguous()
        or not loc_flat.is_contiguous()
        or pos_flat.shape != (rows,)
        or loc_flat.shape != (rows,)
        or cos_sin_cache.ndim != 2
        or cos_sin_cache.shape[1] != head_dim
        or not cos_sin_cache.is_contiguous()
        or q_weight.shape != (head_dim,)
        or k_weight.shape != (head_dim,)
        or not q_weight.is_contiguous()
        or not k_weight.is_contiguous()
        or k_cache.dtype != torch.bfloat16
        or v_cache.dtype != torch.bfloat16
        or not k_cache.is_contiguous()
        or not v_cache.is_contiguous()
    ):
        return None
    q_chunks = _choose_q_chunks(num_q_heads)
    if num_q_heads % q_chunks != 0:
        return None
    num_aiv = _get_num_aiv(qkv)
    q_out = torch.empty((rows, q_size), dtype=torch.bfloat16, device=qkv.device)
    k_cache_2d = k_cache.view(-1, kv_size)
    v_cache_2d = v_cache.view(-1, kv_size)
    kernel = _compile_draft_split_qkv_qknorm_rope(
        num_aiv,
        qkv_cols,
        num_q_heads,
        num_kv_heads,
        q_chunks,
        pos_dtype,
        cs_dtype,
        wq_dtype,
        use_kv_cache=True,
        loc_dtype=loc_dtype,
    )
    kernel(
        qkv,
        pos_flat,
        cos_sin_cache,
        q_weight,
        k_weight,
        loc_flat,
        q_out,
        k_cache_2d,
        v_cache_2d,
        rows,
        float(eps),
    )
    return q_out


@lru_cache(None)
def _compile_dflash_conv_finish_add_rmsnorm(
    num_aiv: int,
    hidden_dim: int,
    group_size: int,
    block_size: int,
):
    VL = _VL
    G = hidden_dim // group_size
    NVEC = hidden_dim // VL
    G_UB_PAD = ((G + VL - 1) // VL) * VL
    SHIFT = int(math.log2(group_size))
    GROUPS_PER_VEC = VL // group_size
    VECS_PER_G_LOAD = VL // GROUPS_PER_VEC
    FULL_LOADS = NVEC // VECS_PER_G_LOAD
    REM_VECS = NVEC % VECS_PER_G_LOAD
    INV_D = 1.0 / float(hidden_dim)
    pass_cfg = {"tl.enable_fast_math": True}
    R_dyn = T.dynamic("R")

    @T.prim_func
    def main_conv_add_norm(
        H: T.Tensor((R_dyn, hidden_dim), "bfloat16"),
        COEF: T.Tensor((R_dyn, 4, G), "bfloat16"),
        BASE: T.Tensor((2, hidden_dim), "bfloat16"),
        RES: T.Tensor((R_dyn, hidden_dim), "bfloat16"),
        W_NORM: T.Tensor((hidden_dim,), "bfloat16"),
        NORM_OUT: T.Tensor((R_dyn, hidden_dim), "bfloat16"),
        RES_OUT: T.Tensor((R_dyn, hidden_dim), "bfloat16"),
        R_s: T.int32,
        eps_s: T.float32,
    ):
        with T.Kernel(num_aiv) as bx:
            x0_ub = T.alloc_shared((hidden_dim,), "bfloat16")
            x1_ub = T.alloc_shared((hidden_dim,), "bfloat16")
            r_ub = T.alloc_shared((hidden_dim,), "bfloat16")
            b0_ub = T.alloc_shared((hidden_dim,), "bfloat16")
            b1_ub = T.alloc_shared((hidden_dim,), "bfloat16")
            wn_ub = T.alloc_shared((hidden_dim,), "bfloat16")
            d0_ub = T.alloc_shared((G_UB_PAD,), "bfloat16")
            d1_ub = T.alloc_shared((G_UB_PAD,), "bfloat16")
            ro_ub = T.alloc_shared((hidden_dim,), "bfloat16")
            no_ub = T.alloc_shared((hidden_dim,), "bfloat16")
            T.annotate_buffer_versions(
                {x0_ub: 2, r_ub: 2, d0_ub: 2, ro_ub: 2, no_ub: 2}
            )

            T.copy(BASE[0, 0:hidden_dim], b0_ub)
            T.copy(BASE[1, 0:hidden_dim], b1_ub)
            T.copy(W_NORM[0:hidden_dim], wn_ub)

            if bx < R_s:
                num_iters = (R_s - bx + num_aiv - 1) // num_aiv
                for it in T.Pipelined(num_iters, num_stages=2):
                    row = bx + it * num_aiv
                    pos_blk = row % block_size
                    T.copy(H[row, 0:hidden_dim], x0_ub)
                    T.copy(RES[row, 0:hidden_dim], r_ub)
                    T.copy(COEF[row, 2, 0:G], d0_ub[0:G])
                    if pos_blk >= 1:
                        T.copy(H[row - 1, 0:hidden_dim], x1_ub)
                        T.copy(COEF[row, 3, 0:G], d1_ub[0:G])
                    with T.SimdVF():
                        m32 = S.pset(32, "PAT_ALL")
                        one_v = S.vdup(T.float32(1.0), "float32", m32)
                        base_idx = S.vshrs(S.vci(0, "int32"), T.int32(SHIFT), m32)
                        acc = S.alloc_local((1,), "float32")
                        acc[0] = S.vdup(T.float32(0.0), "float32", m32)
                        if pos_blk >= 1:
                            for gl in T.serial(FULL_LOADS):
                                d0_v = S.vcvt(
                                    S.vld(d0_ub[gl * VL], "UNPK_B16"),
                                    "float32",
                                    m32,
                                )
                                d1_v = S.vcvt(
                                    S.vld(d1_ub[gl * VL], "UNPK_B16"),
                                    "float32",
                                    m32,
                                )
                                v_start = gl * VECS_PER_G_LOAD
                                for k in T.serial(VECS_PER_G_LOAD):
                                    idx = S.vadds(
                                        base_idx,
                                        T.int32(GROUPS_PER_VEC) * k,
                                        m32,
                                    )
                                    off = (v_start + k) * VL
                                    c0v = S.vadd(
                                        S.vcvt(
                                            S.vld(b0_ub[off], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        ),
                                        S.vselr(d0_v, idx),
                                        m32,
                                    )
                                    c1v = S.vadd(
                                        S.vcvt(
                                            S.vld(b1_ub[off], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        ),
                                        S.vselr(d1_v, idx),
                                        m32,
                                    )
                                    cv = S.vadd(
                                        S.vmul(
                                            c0v,
                                            S.vcvt(
                                                S.vld(x0_ub[off], "UNPK_B16"),
                                                "float32",
                                                m32,
                                            ),
                                            m32,
                                        ),
                                        S.vmul(
                                            c1v,
                                            S.vcvt(
                                                S.vld(x1_ub[off], "UNPK_B16"),
                                                "float32",
                                                m32,
                                            ),
                                            m32,
                                        ),
                                        m32,
                                    )
                                    rn = S.vadd(
                                        S.vcvt(
                                            S.vld(r_ub[off], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        ),
                                        cv,
                                        m32,
                                    )
                                    rn_bf = S.vcvt(rn, "bfloat16", m32)
                                    S.vsts(
                                        ro_ub[off],
                                        rn_bf,
                                        m32,
                                        "PK_B32",
                                    )
                                    rq = S.vcvt(rn_bf, "float32", m32)
                                    S.vmula(acc[0], rq, rq, m32)
                            if REM_VECS > 0:
                                d0_vt = S.vcvt(
                                    S.vld(d0_ub[FULL_LOADS * VL], "UNPK_B16"),
                                    "float32",
                                    m32,
                                )
                                d1_vt = S.vcvt(
                                    S.vld(d1_ub[FULL_LOADS * VL], "UNPK_B16"),
                                    "float32",
                                    m32,
                                )
                                v_start_t = FULL_LOADS * VECS_PER_G_LOAD
                                for k in T.serial(REM_VECS):
                                    idx = S.vadds(
                                        base_idx,
                                        T.int32(GROUPS_PER_VEC) * k,
                                        m32,
                                    )
                                    off = (v_start_t + k) * VL
                                    c0v = S.vadd(
                                        S.vcvt(
                                            S.vld(b0_ub[off], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        ),
                                        S.vselr(d0_vt, idx),
                                        m32,
                                    )
                                    c1v = S.vadd(
                                        S.vcvt(
                                            S.vld(b1_ub[off], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        ),
                                        S.vselr(d1_vt, idx),
                                        m32,
                                    )
                                    cv = S.vadd(
                                        S.vmul(
                                            c0v,
                                            S.vcvt(
                                                S.vld(x0_ub[off], "UNPK_B16"),
                                                "float32",
                                                m32,
                                            ),
                                            m32,
                                        ),
                                        S.vmul(
                                            c1v,
                                            S.vcvt(
                                                S.vld(x1_ub[off], "UNPK_B16"),
                                                "float32",
                                                m32,
                                            ),
                                            m32,
                                        ),
                                        m32,
                                    )
                                    rn = S.vadd(
                                        S.vcvt(
                                            S.vld(r_ub[off], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        ),
                                        cv,
                                        m32,
                                    )
                                    rn_bf = S.vcvt(rn, "bfloat16", m32)
                                    S.vsts(
                                        ro_ub[off],
                                        rn_bf,
                                        m32,
                                        "PK_B32",
                                    )
                                    rq = S.vcvt(rn_bf, "float32", m32)
                                    S.vmula(acc[0], rq, rq, m32)
                        else:
                            for gl in T.serial(FULL_LOADS):
                                d0_v = S.vcvt(
                                    S.vld(d0_ub[gl * VL], "UNPK_B16"),
                                    "float32",
                                    m32,
                                )
                                v_start = gl * VECS_PER_G_LOAD
                                for k in T.serial(VECS_PER_G_LOAD):
                                    idx = S.vadds(
                                        base_idx,
                                        T.int32(GROUPS_PER_VEC) * k,
                                        m32,
                                    )
                                    off = (v_start + k) * VL
                                    c0v = S.vadd(
                                        S.vcvt(
                                            S.vld(b0_ub[off], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        ),
                                        S.vselr(d0_v, idx),
                                        m32,
                                    )
                                    cv = S.vmul(
                                        c0v,
                                        S.vcvt(
                                            S.vld(x0_ub[off], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        ),
                                        m32,
                                    )
                                    rn = S.vadd(
                                        S.vcvt(
                                            S.vld(r_ub[off], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        ),
                                        cv,
                                        m32,
                                    )
                                    rn_bf = S.vcvt(rn, "bfloat16", m32)
                                    S.vsts(
                                        ro_ub[off],
                                        rn_bf,
                                        m32,
                                        "PK_B32",
                                    )
                                    rq = S.vcvt(rn_bf, "float32", m32)
                                    S.vmula(acc[0], rq, rq, m32)
                            if REM_VECS > 0:
                                d0_vt = S.vcvt(
                                    S.vld(d0_ub[FULL_LOADS * VL], "UNPK_B16"),
                                    "float32",
                                    m32,
                                )
                                v_start_t = FULL_LOADS * VECS_PER_G_LOAD
                                for k in T.serial(REM_VECS):
                                    idx = S.vadds(
                                        base_idx,
                                        T.int32(GROUPS_PER_VEC) * k,
                                        m32,
                                    )
                                    off = (v_start_t + k) * VL
                                    c0v = S.vadd(
                                        S.vcvt(
                                            S.vld(b0_ub[off], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        ),
                                        S.vselr(d0_vt, idx),
                                        m32,
                                    )
                                    cv = S.vmul(
                                        c0v,
                                        S.vcvt(
                                            S.vld(x0_ub[off], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        ),
                                        m32,
                                    )
                                    rn = S.vadd(
                                        S.vcvt(
                                            S.vld(r_ub[off], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        ),
                                        cv,
                                        m32,
                                    )
                                    rn_bf = S.vcvt(rn, "bfloat16", m32)
                                    S.vsts(
                                        ro_ub[off],
                                        rn_bf,
                                        m32,
                                        "PK_B32",
                                    )
                                    rq = S.vcvt(rn_bf, "float32", m32)
                                    S.vmula(acc[0], rq, rq, m32)
                        # Accumulator already holds BF16-rounded sum-of-squares
                        # from Pass 1, eliminating the extra reload pass.
                        sq = S.vcadd(acc[0], m32)
                        rstd = S.vdupv(
                            S.vdiv(
                                one_v,
                                S.vsqrt(
                                    S.vadds(
                                        S.vmuls(sq, T.float32(INV_D), m32),
                                        eps_s,
                                        m32,
                                    ),
                                    m32,
                                    precision="ftz_true",
                                ),
                                m32,
                                precision="ftz_true",
                            ),
                            m32,
                        )
                        S.mem_bar("VST_VLD")
                        if hidden_dim % 256 == 0:
                            m16 = S.pset(16, "PAT_ALL")
                            for k in T.serial(hidden_dim // 256):
                                off = k * 256
                                re, ro = S.vld2(ro_ub[off], "DINTLV_B16")
                                we, wo = S.vld2(wn_ub[off], "DINTLV_B16")
                                y0 = S.vmul(
                                    S.vmul(
                                        S.vcvt(re, "float32", m16, part=0),
                                        rstd,
                                        m32,
                                    ),
                                    S.vcvt(we, "float32", m16, part=0),
                                    m32,
                                )
                                y2 = S.vmul(
                                    S.vmul(
                                        S.vcvt(re, "float32", m16, part=1),
                                        rstd,
                                        m32,
                                    ),
                                    S.vcvt(we, "float32", m16, part=1),
                                    m32,
                                )
                                y1 = S.vmul(
                                    S.vmul(
                                        S.vcvt(ro, "float32", m16, part=0),
                                        rstd,
                                        m32,
                                    ),
                                    S.vcvt(wo, "float32", m16, part=0),
                                    m32,
                                )
                                y3 = S.vmul(
                                    S.vmul(
                                        S.vcvt(ro, "float32", m16, part=1),
                                        rstd,
                                        m32,
                                    ),
                                    S.vcvt(wo, "float32", m16, part=1),
                                    m32,
                                )
                                be = T.reinterpret(
                                    S.vor(
                                        T.reinterpret(
                                            S.vcvt(y0, "bfloat16", m32, part=0),
                                            "uint16x128",
                                        ),
                                        T.reinterpret(
                                            S.vcvt(y2, "bfloat16", m32, part=1),
                                            "uint16x128",
                                        ),
                                        m16,
                                    ),
                                    "bfloat16x128",
                                )
                                bo = T.reinterpret(
                                    S.vor(
                                        T.reinterpret(
                                            S.vcvt(y1, "bfloat16", m32, part=0),
                                            "uint16x128",
                                        ),
                                        T.reinterpret(
                                            S.vcvt(y3, "bfloat16", m32, part=1),
                                            "uint16x128",
                                        ),
                                        m16,
                                    ),
                                    "bfloat16x128",
                                )
                                S.vst2(no_ub[off], be, bo)
                        else:
                            for k in T.serial(NVEC):
                                off = k * VL
                                rn = S.vcvt(
                                    S.vld(ro_ub[off], "UNPK_B16"),
                                    "float32",
                                    m32,
                                )
                                wn = S.vcvt(
                                    S.vld(wn_ub[off], "UNPK_B16"),
                                    "float32",
                                    m32,
                                )
                                S.vsts(
                                    no_ub[off],
                                    S.vcvt(
                                        S.vmul(
                                            S.vmul(rn, rstd, m32), wn, m32
                                        ),
                                        "bfloat16",
                                        m32,
                                    ),
                                    m32,
                                    "PK_B32",
                                )
                    T.copy(no_ub, NORM_OUT[row, 0:hidden_dim])
                    T.copy(ro_ub, RES_OUT[row, 0:hidden_dim])

    return _compile_tl(main_conv_add_norm, pass_cfg)


def fused_dflash_conv_finish_add_rmsnorm(
    hidden_states: torch.Tensor,
    coef_all: torch.Tensor,
    base: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    block_size: int,
    group_size: int,
    taps: int,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Fused DFlash grouped-conv finish + residual add + RMSNorm -> ``(norm_out, res_out)``."""
    if not is_tilelang_ascend_available() or taps != 2:
        return None
    if group_size not in (8, 16, 32) or block_size <= 0:
        return None
    if (
        hidden_states.ndim != 2
        or hidden_states.dtype != torch.bfloat16
        or not hidden_states.is_contiguous()
        or coef_all.dtype != torch.bfloat16
        or not coef_all.is_contiguous()
        or base.dtype != torch.bfloat16
        or not base.is_contiguous()
        or residual.dtype != torch.bfloat16
        or not residual.is_contiguous()
        or norm_weight.dtype != torch.bfloat16
        or not norm_weight.is_contiguous()
    ):
        return None
    rows, hidden_dim = hidden_states.shape
    num_groups = hidden_dim // group_size
    if (
        rows == 0
        or hidden_dim % group_size != 0
        or hidden_dim % _VL != 0
        or hidden_dim > _MAX_HIDDEN_DIM
        or coef_all.shape != (rows, 4, num_groups)
        or base.shape != (2, hidden_dim)
        or residual.shape != (rows, hidden_dim)
        or norm_weight.shape != (hidden_dim,)
    ):
        return None
    num_aiv = _get_num_aiv(hidden_states)
    norm_out = torch.empty_like(hidden_states)
    res_out = torch.empty_like(hidden_states)
    kernel = _compile_dflash_conv_finish_add_rmsnorm(
        num_aiv, hidden_dim, group_size, block_size
    )
    kernel(
        hidden_states,
        coef_all,
        base,
        residual,
        norm_weight,
        norm_out,
        res_out,
        rows,
        float(eps),
    )
    return norm_out, res_out


# ---------------------------------------------------------------------------
# OPT 7A: Fused Draft Target-Hidden KV Inject (K-RMSNorm + NeoX RoPE + Store)
# ---------------------------------------------------------------------------


@lru_cache(None)
def _compile_draft_kv_knorm_rope_store(
    num_aiv: int,
    total_cols: int,
    num_kv_heads: int,
    pos_dtype: str,
    loc_dtype: str,
    cs_dtype: str,
    w_dtype: str,
    use_commit_lens: bool,
):
    D = _HEAD_DIM
    VL = _VL
    KV_SIZE = num_kv_heads * D
    INV_D = 1.0 / float(D)
    cs_is_bf16 = cs_dtype == "bfloat16"
    w_is_bf16 = w_dtype == "bfloat16"
    pass_cfg = {"tl.enable_fast_math": True}
    R_dyn = T.dynamic("R")
    P_dyn = T.dynamic("P")
    CAP_dyn = T.dynamic("CAP")
    BS_dyn = T.dynamic("BS")

    if use_commit_lens:

        @T.prim_func
        def main_draft_kv_store_prefix(
            KV_ALL: T.Tensor((R_dyn, total_cols), "bfloat16"),
            POS: T.Tensor((R_dyn,), pos_dtype),
            COS_SIN: T.Tensor((P_dyn, D), cs_dtype),
            W_K: T.Tensor((D,), w_dtype),
            LOC: T.Tensor((R_dyn,), loc_dtype),
            COMMIT_LENS: T.Tensor((BS_dyn,), "int32"),
            K_CACHE: T.Tensor((CAP_dyn, KV_SIZE), "bfloat16"),
            V_CACHE: T.Tensor((CAP_dyn, KV_SIZE), "bfloat16"),
            R_s: T.int32,
            col_off: T.int32,
            block_size: T.int32,
            eps_s: T.float32,
        ):
            with T.Kernel(num_aiv) as bx:
                k_in_ub = T.alloc_shared((KV_SIZE,), "bfloat16")
                k_out_ub = T.alloc_shared((KV_SIZE,), "bfloat16")
                v_ub = T.alloc_shared((KV_SIZE,), "bfloat16")
                cs_ub = T.alloc_shared((D,), cs_dtype)
                wk_ub = T.alloc_shared((D,), w_dtype)

                T.copy(W_K[0:D], wk_ub)

                if bx < R_s:
                    num_iters = (R_s - bx + num_aiv - 1) // num_aiv
                    for it in T.serial(num_iters):
                        row = bx + it * num_aiv
                        req = row // block_size
                        within = row % block_size
                        cl = COMMIT_LENS[req]
                        loc = LOC[row]
                        do_write = T.if_then_else(
                            within < cl,
                            T.if_then_else(loc > 0, 1, 0),
                            0,
                        )
                        if do_write == 1:
                            pos = POS[row]
                            T.copy(
                                KV_ALL[row, col_off : col_off + KV_SIZE], k_in_ub
                            )
                            T.copy(
                                KV_ALL[
                                    row,
                                    col_off + KV_SIZE : col_off + 2 * KV_SIZE,
                                ],
                                v_ub,
                            )
                            T.copy(COS_SIN[pos, 0:D], cs_ub)
                            with T.SimdVF():
                                m32 = S.pset(32, "PAT_ALL")
                                one_v = S.vdup(T.float32(1.0), "float32", m32)
                                cos_v = (
                                    S.vcvt(
                                        S.vld(cs_ub[0], "UNPK_B16"), "float32", m32
                                    )
                                    if cs_is_bf16
                                    else S.vld(cs_ub[0])
                                )
                                sin_v = (
                                    S.vcvt(
                                        S.vld(cs_ub[VL], "UNPK_B16"),
                                        "float32",
                                        m32,
                                    )
                                    if cs_is_bf16
                                    else S.vld(cs_ub[VL])
                                )
                                w0 = (
                                    S.vcvt(
                                        S.vld(wk_ub[0], "UNPK_B16"), "float32", m32
                                    )
                                    if w_is_bf16
                                    else S.vld(wk_ub[0])
                                )
                                w1 = (
                                    S.vcvt(
                                        S.vld(wk_ub[VL], "UNPK_B16"),
                                        "float32",
                                        m32,
                                    )
                                    if w_is_bf16
                                    else S.vld(wk_ub[VL])
                                )
                                for h in T.serial(num_kv_heads):
                                    off = h * D
                                    x0 = S.vcvt(
                                        S.vld(k_in_ub[off], "UNPK_B16"),
                                        "float32",
                                        m32,
                                    )
                                    x1 = S.vcvt(
                                        S.vld(k_in_ub[off + VL], "UNPK_B16"),
                                        "float32",
                                        m32,
                                    )
                                    sq = S.vcadd(
                                        S.vadd(
                                            S.vmul(x0, x0, m32),
                                            S.vmul(x1, x1, m32),
                                            m32,
                                        ),
                                        m32,
                                    )
                                    var_v = S.vadds(
                                        S.vmuls(sq, T.float32(INV_D), m32),
                                        eps_s,
                                        m32,
                                    )
                                    rstd_v = S.vdupv(
                                        S.vdiv(
                                            one_v,
                                            S.vsqrt(
                                                var_v, m32, precision="ftz_true"
                                            ),
                                            m32,
                                            precision="ftz_true",
                                        ),
                                        m32,
                                    )
                                    y0 = S.vmul(
                                        S.vmul(x0, rstd_v, m32), w0, m32
                                    )
                                    y1 = S.vmul(
                                        S.vmul(x1, rstd_v, m32), w1, m32
                                    )
                                    o0 = S.vsub(
                                        S.vmul(y0, cos_v, m32),
                                        S.vmul(y1, sin_v, m32),
                                        m32,
                                    )
                                    o1 = S.vadd(
                                        S.vmul(y0, sin_v, m32),
                                        S.vmul(y1, cos_v, m32),
                                        m32,
                                    )
                                    S.vsts(
                                        k_out_ub[off],
                                        S.vcvt(o0, "bfloat16", m32),
                                        m32,
                                        "PK_B32",
                                    )
                                    S.vsts(
                                        k_out_ub[off + VL],
                                        S.vcvt(o1, "bfloat16", m32),
                                        m32,
                                        "PK_B32",
                                    )
                            T.copy(k_out_ub, K_CACHE[loc, 0:KV_SIZE])
                            T.copy(v_ub, V_CACHE[loc, 0:KV_SIZE])

        return _compile_tl(main_draft_kv_store_prefix, pass_cfg)

    @T.prim_func
    def main_draft_kv_store(
        KV_ALL: T.Tensor((R_dyn, total_cols), "bfloat16"),
        POS: T.Tensor((R_dyn,), pos_dtype),
        COS_SIN: T.Tensor((P_dyn, D), cs_dtype),
        W_K: T.Tensor((D,), w_dtype),
        LOC: T.Tensor((R_dyn,), loc_dtype),
        K_CACHE: T.Tensor((CAP_dyn, KV_SIZE), "bfloat16"),
        V_CACHE: T.Tensor((CAP_dyn, KV_SIZE), "bfloat16"),
        R_s: T.int32,
        col_off: T.int32,
        eps_s: T.float32,
    ):
        with T.Kernel(num_aiv) as bx:
            k_in_ub = T.alloc_shared((KV_SIZE,), "bfloat16")
            k_out_ub = T.alloc_shared((KV_SIZE,), "bfloat16")
            v_ub = T.alloc_shared((KV_SIZE,), "bfloat16")
            cs_ub = T.alloc_shared((D,), cs_dtype)
            wk_ub = T.alloc_shared((D,), w_dtype)

            T.copy(W_K[0:D], wk_ub)

            if bx < R_s:
                num_iters = (R_s - bx + num_aiv - 1) // num_aiv
                for it in T.serial(num_iters):
                    row = bx + it * num_aiv
                    loc = LOC[row]
                    if loc > 0:
                        pos = POS[row]
                        T.copy(
                            KV_ALL[row, col_off : col_off + KV_SIZE], k_in_ub
                        )
                        T.copy(
                            KV_ALL[
                                row, col_off + KV_SIZE : col_off + 2 * KV_SIZE
                            ],
                            v_ub,
                        )
                        T.copy(COS_SIN[pos, 0:D], cs_ub)
                        with T.SimdVF():
                            m32 = S.pset(32, "PAT_ALL")
                            one_v = S.vdup(T.float32(1.0), "float32", m32)
                            cos_v = (
                                S.vcvt(
                                    S.vld(cs_ub[0], "UNPK_B16"), "float32", m32
                                )
                                if cs_is_bf16
                                else S.vld(cs_ub[0])
                            )
                            sin_v = (
                                S.vcvt(
                                    S.vld(cs_ub[VL], "UNPK_B16"),
                                    "float32",
                                    m32,
                                )
                                if cs_is_bf16
                                else S.vld(cs_ub[VL])
                            )
                            w0 = (
                                S.vcvt(
                                    S.vld(wk_ub[0], "UNPK_B16"), "float32", m32
                                )
                                if w_is_bf16
                                else S.vld(wk_ub[0])
                            )
                            w1 = (
                                S.vcvt(
                                    S.vld(wk_ub[VL], "UNPK_B16"),
                                    "float32",
                                    m32,
                                )
                                if w_is_bf16
                                else S.vld(wk_ub[VL])
                            )
                            for h in T.serial(num_kv_heads):
                                off = h * D
                                x0 = S.vcvt(
                                    S.vld(k_in_ub[off], "UNPK_B16"),
                                    "float32",
                                    m32,
                                )
                                x1 = S.vcvt(
                                    S.vld(k_in_ub[off + VL], "UNPK_B16"),
                                    "float32",
                                    m32,
                                )
                                sq = S.vcadd(
                                    S.vadd(
                                        S.vmul(x0, x0, m32),
                                        S.vmul(x1, x1, m32),
                                        m32,
                                    ),
                                    m32,
                                )
                                var_v = S.vadds(
                                    S.vmuls(sq, T.float32(INV_D), m32),
                                    eps_s,
                                    m32,
                                )
                                rstd_v = S.vdupv(
                                    S.vdiv(
                                        one_v,
                                        S.vsqrt(
                                            var_v, m32, precision="ftz_true"
                                        ),
                                        m32,
                                        precision="ftz_true",
                                    ),
                                    m32,
                                )
                                y0 = S.vmul(S.vmul(x0, rstd_v, m32), w0, m32)
                                y1 = S.vmul(S.vmul(x1, rstd_v, m32), w1, m32)
                                o0 = S.vsub(
                                    S.vmul(y0, cos_v, m32),
                                    S.vmul(y1, sin_v, m32),
                                    m32,
                                )
                                o1 = S.vadd(
                                    S.vmul(y0, sin_v, m32),
                                    S.vmul(y1, cos_v, m32),
                                    m32,
                                )
                                S.vsts(
                                    k_out_ub[off],
                                    S.vcvt(o0, "bfloat16", m32),
                                    m32,
                                    "PK_B32",
                                )
                                S.vsts(
                                    k_out_ub[off + VL],
                                    S.vcvt(o1, "bfloat16", m32),
                                    m32,
                                    "PK_B32",
                                )
                        T.copy(k_out_ub, K_CACHE[loc, 0:KV_SIZE])
                        T.copy(v_ub, V_CACHE[loc, 0:KV_SIZE])

    return _compile_tl(main_draft_kv_store, pass_cfg)


def fused_draft_kv_knorm_rope_store(
    kv_all: torch.Tensor,
    col_offset: int,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    k_weight: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cache_loc: torch.Tensor,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
    commit_lens: Optional[torch.Tensor] = None,
    block_size: int = 0,
) -> bool:
    """Fused draft KV slice + weighted K-RMSNorm + NeoX RoPE + direct KV cache store."""
    if (
        not is_tilelang_ascend_available()
        or head_dim != _HEAD_DIM
        or not (0 < num_kv_heads <= _MAX_KV_HEADS)
    ):
        return False
    if kv_all.ndim != 2 or kv_all.dtype != torch.bfloat16 or not kv_all.is_contiguous():
        return False
    rows, total_cols = kv_all.shape
    kv_size = num_kv_heads * head_dim
    if rows == 0 or col_offset < 0 or col_offset + 2 * kv_size > total_cols:
        return False
    pos_flat = positions.reshape(-1)
    loc_flat = cache_loc.reshape(-1)
    pos_dtype = _torch_int_dtype_name(pos_flat)
    loc_dtype = _torch_int_dtype_name(loc_flat)
    cs_dtype = _torch_float_dtype_name(cos_sin_cache)
    wk_dtype = _torch_float_dtype_name(k_weight)
    if (
        pos_dtype is None
        or loc_dtype is None
        or cs_dtype is None
        or wk_dtype is None
        or not pos_flat.is_contiguous()
        or not loc_flat.is_contiguous()
        or pos_flat.shape != (rows,)
        or loc_flat.shape != (rows,)
        or cos_sin_cache.ndim != 2
        or cos_sin_cache.shape[1] != head_dim
        or not cos_sin_cache.is_contiguous()
        or k_weight.shape != (head_dim,)
        or not k_weight.is_contiguous()
        or k_cache.dtype != torch.bfloat16
        or v_cache.dtype != torch.bfloat16
        or not k_cache.is_contiguous()
        or not v_cache.is_contiguous()
    ):
        return False
    if commit_lens is not None:
        if (
            block_size <= 0
            or commit_lens.ndim != 1
            or commit_lens.dtype != torch.int32
            or not commit_lens.is_contiguous()
            or rows != commit_lens.numel() * block_size
        ):
            return False
        use_commit = True
    else:
        use_commit = False
    num_aiv = _get_num_aiv(kv_all)
    k_cache_2d = k_cache.view(-1, kv_size)
    v_cache_2d = v_cache.view(-1, kv_size)
    kernel = _compile_draft_kv_knorm_rope_store(
        num_aiv,
        total_cols,
        num_kv_heads,
        pos_dtype,
        loc_dtype,
        cs_dtype,
        wk_dtype,
        use_commit,
    )
    if use_commit:
        kernel(
            kv_all,
            pos_flat,
            cos_sin_cache,
            k_weight,
            loc_flat,
            commit_lens,
            k_cache_2d,
            v_cache_2d,
            rows,
            int(col_offset),
            int(block_size),
            float(eps),
        )
    else:
        kernel(
            kv_all,
            pos_flat,
            cos_sin_cache,
            k_weight,
            loc_flat,
            k_cache_2d,
            v_cache_2d,
            rows,
            int(col_offset),
            float(eps),
        )
    return True


@lru_cache(None)
def _compile_draft_kv_knorm_rope_store_all5(
    num_aiv: int,
    total_cols: int,
    num_kv_heads: int,
    pos_dtype: str,
    loc_dtype: str,
    cs_dtype: str,
    w_dtype: str,
    use_commit_lens: bool,
):
    """Single-launch 5-layer fused draft KV inject (K-RMSNorm + NeoX RoPE + Store)."""
    D = _HEAD_DIM
    VL = _VL
    KV_SIZE = num_kv_heads * D
    INV_D = 1.0 / float(D)
    cs_is_bf16 = cs_dtype == "bfloat16"
    w_is_bf16 = w_dtype == "bfloat16"
    pass_cfg = {"tl.enable_fast_math": True}
    R_dyn = T.dynamic("R")
    P_dyn = T.dynamic("P")
    CAP_dyn = T.dynamic("CAP")
    BS_dyn = T.dynamic("BS")

    if use_commit_lens:

        @T.prim_func
        def main_draft_kv_all5_prefix(
            KV_ALL: T.Tensor((R_dyn, total_cols), "bfloat16"),
            POS: T.Tensor((R_dyn,), pos_dtype),
            COS_SIN: T.Tensor((P_dyn, D), cs_dtype),
            W_K_ALL: T.Tensor((5, D), w_dtype),
            LOC: T.Tensor((R_dyn,), loc_dtype),
            COMMIT_LENS: T.Tensor((BS_dyn,), "int32"),
            K0: T.Tensor((CAP_dyn, KV_SIZE), "bfloat16"),
            V0: T.Tensor((CAP_dyn, KV_SIZE), "bfloat16"),
            K1: T.Tensor((CAP_dyn, KV_SIZE), "bfloat16"),
            V1: T.Tensor((CAP_dyn, KV_SIZE), "bfloat16"),
            K2: T.Tensor((CAP_dyn, KV_SIZE), "bfloat16"),
            V2: T.Tensor((CAP_dyn, KV_SIZE), "bfloat16"),
            K3: T.Tensor((CAP_dyn, KV_SIZE), "bfloat16"),
            V3: T.Tensor((CAP_dyn, KV_SIZE), "bfloat16"),
            K4: T.Tensor((CAP_dyn, KV_SIZE), "bfloat16"),
            V4: T.Tensor((CAP_dyn, KV_SIZE), "bfloat16"),
            R_s: T.int32,
            block_size: T.int32,
            eps_s: T.float32,
        ):
            with T.Kernel(num_aiv) as bx:
                k_in_ub = T.alloc_shared((KV_SIZE,), "bfloat16")
                k_out_ub = T.alloc_shared((KV_SIZE,), "bfloat16")
                v_ub = T.alloc_shared((KV_SIZE,), "bfloat16")
                cs_ub = T.alloc_shared((D,), cs_dtype)
                wk_all_ub = T.alloc_shared((5, D), w_dtype)
                T.annotate_buffer_versions(
                    {k_in_ub: 2, k_out_ub: 2, v_ub: 2, cs_ub: 2}
                )
                T.copy(W_K_ALL[0:5, 0:D], wk_all_ub)

                total_tasks = R_s * 5
                if bx < total_tasks:
                    num_iters = (total_tasks - bx + num_aiv - 1) // num_aiv
                    for it in T.Pipelined(num_iters, num_stages=2):
                        t_id = bx + it * num_aiv
                        row = t_id // 5
                        lid = t_id % 5
                        req = row // block_size
                        within = row % block_size
                        cl = COMMIT_LENS[req]
                        loc = LOC[row]
                        do_write = T.if_then_else(
                            within < cl, T.if_then_else(loc > 0, 1, 0), 0
                        )
                        if do_write == 1:
                            pos = POS[row]
                            col_off = lid * (2 * KV_SIZE)
                            T.copy(
                                KV_ALL[row, col_off : col_off + KV_SIZE],
                                k_in_ub,
                            )
                            T.copy(
                                KV_ALL[
                                    row,
                                    col_off + KV_SIZE : col_off + 2 * KV_SIZE,
                                ],
                                v_ub,
                            )
                            T.copy(COS_SIN[pos, 0:D], cs_ub)
                            with T.SimdVF():
                                m32 = S.pset(32, "PAT_ALL")
                                one_v = S.vdup(T.float32(1.0), "float32", m32)
                                cos_v = (
                                    S.vcvt(
                                        S.vld(cs_ub[0], "UNPK_B16"),
                                        "float32",
                                        m32,
                                    )
                                    if cs_is_bf16
                                    else S.vld(cs_ub[0])
                                )
                                sin_v = (
                                    S.vcvt(
                                        S.vld(cs_ub[VL], "UNPK_B16"),
                                        "float32",
                                        m32,
                                    )
                                    if cs_is_bf16
                                    else S.vld(cs_ub[VL])
                                )
                                w0 = (
                                    S.vcvt(
                                        S.vld(wk_all_ub[lid, 0], "UNPK_B16"),
                                        "float32",
                                        m32,
                                    )
                                    if w_is_bf16
                                    else S.vld(wk_all_ub[lid, 0])
                                )
                                w1 = (
                                    S.vcvt(
                                        S.vld(wk_all_ub[lid, VL], "UNPK_B16"),
                                        "float32",
                                        m32,
                                    )
                                    if w_is_bf16
                                    else S.vld(wk_all_ub[lid, VL])
                                )
                                for h in T.serial(num_kv_heads):
                                    off = h * D
                                    x0 = S.vcvt(
                                        S.vld(k_in_ub[off], "UNPK_B16"),
                                        "float32",
                                        m32,
                                    )
                                    x1 = S.vcvt(
                                        S.vld(k_in_ub[off + VL], "UNPK_B16"),
                                        "float32",
                                        m32,
                                    )
                                    sq = S.vcadd(
                                        S.vadd(
                                            S.vmul(x0, x0, m32),
                                            S.vmul(x1, x1, m32),
                                            m32,
                                        ),
                                        m32,
                                    )
                                    rstd_v = S.vdupv(
                                        S.vdiv(
                                            one_v,
                                            S.vsqrt(
                                                S.vadds(
                                                    S.vmuls(
                                                        sq,
                                                        T.float32(INV_D),
                                                        m32,
                                                    ),
                                                    eps_s,
                                                    m32,
                                                ),
                                                m32,
                                                precision="ftz_true",
                                            ),
                                            m32,
                                            precision="ftz_true",
                                        ),
                                        m32,
                                    )
                                    y0 = S.vmul(
                                        S.vmul(x0, rstd_v, m32), w0, m32
                                    )
                                    y1 = S.vmul(
                                        S.vmul(x1, rstd_v, m32), w1, m32
                                    )
                                    S.vsts(
                                        k_out_ub[off],
                                        S.vcvt(
                                            S.vsub(
                                                S.vmul(y0, cos_v, m32),
                                                S.vmul(y1, sin_v, m32),
                                                m32,
                                            ),
                                            "bfloat16",
                                            m32,
                                        ),
                                        m32,
                                        "PK_B32",
                                    )
                                    S.vsts(
                                        k_out_ub[off + VL],
                                        S.vcvt(
                                            S.vadd(
                                                S.vmul(y0, sin_v, m32),
                                                S.vmul(y1, cos_v, m32),
                                                m32,
                                            ),
                                            "bfloat16",
                                            m32,
                                        ),
                                        m32,
                                        "PK_B32",
                                    )
                            if lid == 0:
                                T.copy(k_out_ub, K0[loc, 0:KV_SIZE])
                                T.copy(v_ub, V0[loc, 0:KV_SIZE])
                            elif lid == 1:
                                T.copy(k_out_ub, K1[loc, 0:KV_SIZE])
                                T.copy(v_ub, V1[loc, 0:KV_SIZE])
                            elif lid == 2:
                                T.copy(k_out_ub, K2[loc, 0:KV_SIZE])
                                T.copy(v_ub, V2[loc, 0:KV_SIZE])
                            elif lid == 3:
                                T.copy(k_out_ub, K3[loc, 0:KV_SIZE])
                                T.copy(v_ub, V3[loc, 0:KV_SIZE])
                            else:
                                T.copy(k_out_ub, K4[loc, 0:KV_SIZE])
                                T.copy(v_ub, V4[loc, 0:KV_SIZE])

        return _compile_tl(main_draft_kv_all5_prefix, pass_cfg)

    @T.prim_func
    def main_draft_kv_all5(
        KV_ALL: T.Tensor((R_dyn, total_cols), "bfloat16"),
        POS: T.Tensor((R_dyn,), pos_dtype),
        COS_SIN: T.Tensor((P_dyn, D), cs_dtype),
        W_K_ALL: T.Tensor((5, D), w_dtype),
        LOC: T.Tensor((R_dyn,), loc_dtype),
        K0: T.Tensor((CAP_dyn, KV_SIZE), "bfloat16"),
        V0: T.Tensor((CAP_dyn, KV_SIZE), "bfloat16"),
        K1: T.Tensor((CAP_dyn, KV_SIZE), "bfloat16"),
        V1: T.Tensor((CAP_dyn, KV_SIZE), "bfloat16"),
        K2: T.Tensor((CAP_dyn, KV_SIZE), "bfloat16"),
        V2: T.Tensor((CAP_dyn, KV_SIZE), "bfloat16"),
        K3: T.Tensor((CAP_dyn, KV_SIZE), "bfloat16"),
        V3: T.Tensor((CAP_dyn, KV_SIZE), "bfloat16"),
        K4: T.Tensor((CAP_dyn, KV_SIZE), "bfloat16"),
        V4: T.Tensor((CAP_dyn, KV_SIZE), "bfloat16"),
        R_s: T.int32,
        eps_s: T.float32,
    ):
        with T.Kernel(num_aiv) as bx:
            k_in_ub = T.alloc_shared((KV_SIZE,), "bfloat16")
            k_out_ub = T.alloc_shared((KV_SIZE,), "bfloat16")
            v_ub = T.alloc_shared((KV_SIZE,), "bfloat16")
            cs_ub = T.alloc_shared((D,), cs_dtype)
            wk_all_ub = T.alloc_shared((5, D), w_dtype)
            T.annotate_buffer_versions(
                {k_in_ub: 2, k_out_ub: 2, v_ub: 2, cs_ub: 2}
            )
            T.copy(W_K_ALL[0:5, 0:D], wk_all_ub)

            total_tasks = R_s * 5
            if bx < total_tasks:
                num_iters = (total_tasks - bx + num_aiv - 1) // num_aiv
                for it in T.Pipelined(num_iters, num_stages=2):
                    t_id = bx + it * num_aiv
                    row = t_id // 5
                    lid = t_id % 5
                    loc = LOC[row]
                    if loc > 0:
                        pos = POS[row]
                        col_off = lid * (2 * KV_SIZE)
                        T.copy(
                            KV_ALL[row, col_off : col_off + KV_SIZE], k_in_ub
                        )
                        T.copy(
                            KV_ALL[
                                row, col_off + KV_SIZE : col_off + 2 * KV_SIZE
                            ],
                            v_ub,
                        )
                        T.copy(COS_SIN[pos, 0:D], cs_ub)
                        with T.SimdVF():
                            m32 = S.pset(32, "PAT_ALL")
                            one_v = S.vdup(T.float32(1.0), "float32", m32)
                            cos_v = (
                                S.vcvt(
                                    S.vld(cs_ub[0], "UNPK_B16"),
                                    "float32",
                                    m32,
                                )
                                if cs_is_bf16
                                else S.vld(cs_ub[0])
                            )
                            sin_v = (
                                S.vcvt(
                                    S.vld(cs_ub[VL], "UNPK_B16"),
                                    "float32",
                                    m32,
                                )
                                if cs_is_bf16
                                else S.vld(cs_ub[VL])
                            )
                            w0 = (
                                S.vcvt(
                                    S.vld(wk_all_ub[lid, 0], "UNPK_B16"),
                                    "float32",
                                    m32,
                                )
                                if w_is_bf16
                                else S.vld(wk_all_ub[lid, 0])
                            )
                            w1 = (
                                S.vcvt(
                                    S.vld(wk_all_ub[lid, VL], "UNPK_B16"),
                                    "float32",
                                    m32,
                                )
                                if w_is_bf16
                                else S.vld(wk_all_ub[lid, VL])
                            )
                            for h in T.serial(num_kv_heads):
                                off = h * D
                                x0 = S.vcvt(
                                    S.vld(k_in_ub[off], "UNPK_B16"),
                                    "float32",
                                    m32,
                                )
                                x1 = S.vcvt(
                                    S.vld(k_in_ub[off + VL], "UNPK_B16"),
                                    "float32",
                                    m32,
                                )
                                sq = S.vcadd(
                                    S.vadd(
                                        S.vmul(x0, x0, m32),
                                        S.vmul(x1, x1, m32),
                                        m32,
                                    ),
                                    m32,
                                )
                                rstd_v = S.vdupv(
                                    S.vdiv(
                                        one_v,
                                        S.vsqrt(
                                            S.vadds(
                                                S.vmuls(
                                                    sq, T.float32(INV_D), m32
                                                ),
                                                eps_s,
                                                m32,
                                            ),
                                            m32,
                                            precision="ftz_true",
                                        ),
                                        m32,
                                        precision="ftz_true",
                                    ),
                                    m32,
                                )
                                y0 = S.vmul(S.vmul(x0, rstd_v, m32), w0, m32)
                                y1 = S.vmul(S.vmul(x1, rstd_v, m32), w1, m32)
                                S.vsts(
                                    k_out_ub[off],
                                    S.vcvt(
                                        S.vsub(
                                            S.vmul(y0, cos_v, m32),
                                            S.vmul(y1, sin_v, m32),
                                            m32,
                                        ),
                                        "bfloat16",
                                        m32,
                                    ),
                                    m32,
                                    "PK_B32",
                                )
                                S.vsts(
                                    k_out_ub[off + VL],
                                    S.vcvt(
                                        S.vadd(
                                            S.vmul(y0, sin_v, m32),
                                            S.vmul(y1, cos_v, m32),
                                            m32,
                                        ),
                                        "bfloat16",
                                        m32,
                                    ),
                                    m32,
                                    "PK_B32",
                                )
                        if lid == 0:
                            T.copy(k_out_ub, K0[loc, 0:KV_SIZE])
                            T.copy(v_ub, V0[loc, 0:KV_SIZE])
                        elif lid == 1:
                            T.copy(k_out_ub, K1[loc, 0:KV_SIZE])
                            T.copy(v_ub, V1[loc, 0:KV_SIZE])
                        elif lid == 2:
                            T.copy(k_out_ub, K2[loc, 0:KV_SIZE])
                            T.copy(v_ub, V2[loc, 0:KV_SIZE])
                        elif lid == 3:
                            T.copy(k_out_ub, K3[loc, 0:KV_SIZE])
                            T.copy(v_ub, V3[loc, 0:KV_SIZE])
                        else:
                            T.copy(k_out_ub, K4[loc, 0:KV_SIZE])
                            T.copy(v_ub, V4[loc, 0:KV_SIZE])

    return _compile_tl(main_draft_kv_all5, pass_cfg)


def fused_draft_kv_knorm_rope_store_all_layers(
    kv_all: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    k_weights_stacked: torch.Tensor,
    k_caches: list[torch.Tensor],
    v_caches: list[torch.Tensor],
    cache_loc: torch.Tensor,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
    commit_lens: Optional[torch.Tensor] = None,
    block_size: int = 0,
) -> bool:
    """Single-launch fused 5-layer draft KV inject (K-RMSNorm + NeoX RoPE + KV Store)."""
    if (
        not is_tilelang_ascend_available()
        or len(k_caches) != 5
        or len(v_caches) != 5
        or head_dim != _HEAD_DIM
        or not (0 < num_kv_heads <= _MAX_KV_HEADS)
    ):
        return False
    if kv_all.ndim != 2 or kv_all.dtype != torch.bfloat16 or not kv_all.is_contiguous():
        return False
    rows, total_cols = kv_all.shape
    kv_size = num_kv_heads * head_dim
    if rows == 0 or total_cols < 10 * kv_size:
        return False
    pos_flat = positions.reshape(-1)
    loc_flat = cache_loc.reshape(-1)
    pos_dtype = _torch_int_dtype_name(pos_flat)
    loc_dtype = _torch_int_dtype_name(loc_flat)
    cs_dtype = _torch_float_dtype_name(cos_sin_cache)
    wk_dtype = _torch_float_dtype_name(k_weights_stacked)
    if (
        pos_dtype is None
        or loc_dtype is None
        or cs_dtype is None
        or wk_dtype is None
        or not pos_flat.is_contiguous()
        or not loc_flat.is_contiguous()
        or pos_flat.shape != (rows,)
        or loc_flat.shape != (rows,)
        or cos_sin_cache.ndim != 2
        or cos_sin_cache.shape[1] != head_dim
        or not cos_sin_cache.is_contiguous()
        or k_weights_stacked.shape != (5, head_dim)
        or not k_weights_stacked.is_contiguous()
    ):
        return False
    k_2d = []
    v_2d = []
    cap0 = None
    for kc, vc in zip(k_caches, v_caches):
        if (
            kc.dtype != torch.bfloat16
            or vc.dtype != torch.bfloat16
            or not kc.is_contiguous()
            or not vc.is_contiguous()
        ):
            return False
        k2 = kc.view(-1, kv_size)
        v2 = vc.view(-1, kv_size)
        if cap0 is None:
            cap0 = k2.shape[0]
        if k2.shape[0] != cap0 or v2.shape[0] != cap0:
            return False
        k_2d.append(k2)
        v_2d.append(v2)
    if commit_lens is not None:
        if (
            block_size <= 0
            or commit_lens.ndim != 1
            or commit_lens.dtype != torch.int32
            or not commit_lens.is_contiguous()
            or rows != commit_lens.numel() * block_size
        ):
            return False
        use_commit = True
    else:
        use_commit = False
    num_aiv = _get_num_aiv(kv_all)
    kernel = _compile_draft_kv_knorm_rope_store_all5(
        num_aiv,
        total_cols,
        num_kv_heads,
        pos_dtype,
        loc_dtype,
        cs_dtype,
        wk_dtype,
        use_commit,
    )
    if use_commit:
        kernel(
            kv_all,
            pos_flat,
            cos_sin_cache,
            k_weights_stacked,
            loc_flat,
            commit_lens,
            k_2d[0],
            v_2d[0],
            k_2d[1],
            v_2d[1],
            k_2d[2],
            v_2d[2],
            k_2d[3],
            v_2d[3],
            k_2d[4],
            v_2d[4],
            rows,
            int(block_size),
            float(eps),
        )
    else:
        kernel(
            kv_all,
            pos_flat,
            cos_sin_cache,
            k_weights_stacked,
            loc_flat,
            k_2d[0],
            v_2d[0],
            k_2d[1],
            v_2d[1],
            k_2d[2],
            v_2d[2],
            k_2d[3],
            v_2d[3],
            k_2d[4],
            v_2d[4],
            rows,
            float(eps),
        )
    return True


# ---------------------------------------------------------------------------
# Wave 3: On-the-Fly Single-Path Fused CandidateSelector Walk + PredictAcceptance
# ---------------------------------------------------------------------------


@lru_cache(None)
def _compile_dflash_selector_walk(
    num_aiv: int,
    vocab_size: int,
    rank: int,
    top_k: int,
    gamma_max: int,
    cand_dtype: str,
    anchor_dtype: str,
    unary_dtype: str,
    with_confidence: bool,
):
    """Single-path on-the-fly CandidateSelector walk + online acceptance prediction.

    Computes only the realized predecessor row per slot (16x less codebook
    gather and dot-product work than full KxK lattice materialization) while
    matching ``build_lattice + sample_path + _walked_confidence`` numerically
    across both greedy and non-greedy rows.
    """
    VL = _VL
    R_CHUNKS = rank // 256
    unary_is_bf16 = unary_dtype == "bfloat16"
    pass_cfg = {"tl.enable_fast_math": True}
    BS_dyn = T.dynamic("BS")
    G_dyn = T.dynamic("G")

    if with_confidence:

        @T.prim_func
        def main_selector_walk_conf(
            PRED_TAB: T.Tensor((vocab_size, rank), "bfloat16"),
            SUCC_TAB: T.Tensor((vocab_size, rank), "bfloat16"),
            HIDDEN: T.Tensor((BS_dyn, G_dyn, rank), "bfloat16"),
            CAND_IDS: T.Tensor((BS_dyn, G_dyn, top_k), cand_dtype),
            UNARY: T.Tensor((BS_dyn, G_dyn, top_k), unary_dtype),
            ANCHOR_IDS: T.Tensor((BS_dyn,), anchor_dtype),
            UNIFORMS: T.Tensor((BS_dyn, gamma_max), "float32"),
            TEMPS: T.Tensor((BS_dyn,), "float32"),
            GREEDY: T.Tensor((BS_dyn,), "uint8"),
            SLOPE: T.Tensor((1,), "float32"),
            INTERCEPTS: T.Tensor((gamma_max,), "float32"),
            TOKENS_OUT: T.Tensor((BS_dyn, G_dyn), "int64"),
            CAND_OUT: T.Tensor((BS_dyn, gamma_max, top_k), "int64"),
            Q_OUT: T.Tensor((BS_dyn, gamma_max, top_k), "float32"),
            FEAT_OUT: T.Tensor((BS_dyn, gamma_max), "float32"),
            CONF_OUT: T.Tensor((BS_dyn, gamma_max), "float32"),
            BS_s: T.int32,
            G_s: T.int32,
        ):
            with T.Kernel(num_aiv) as bx:
                h_ub = T.alloc_shared((rank,), "bfloat16")
                a_ub = T.alloc_shared((rank,), "bfloat16")
                b_ub = T.alloc_shared((top_k, rank), "bfloat16")
                cid_ub = T.alloc_shared((top_k,), "int64")
                u_ub = T.alloc_shared((VL,), unary_dtype)
                scores_ub = T.alloc_shared((VL,), "float32")
                probs_ub = T.alloc_shared((VL,), "float32")
                unif_ub = T.alloc_shared((gamma_max,), "float32")
                inter_ub = T.alloc_shared((gamma_max,), "float32")
                tok_out_ub = T.alloc_shared((gamma_max,), "int64")
                cand_out_ub = T.alloc_shared((gamma_max, top_k), "int64")
                q_out_ub = T.alloc_shared((gamma_max, top_k), "float32")
                feat_out_ub = T.alloc_shared((gamma_max,), "float32")
                conf_out_ub = T.alloc_shared((gamma_max,), "float32")
                scalar_f = T.alloc_shared((8,), "float32")
                scalar_i = T.alloc_shared((8,), "int32")

                T.copy(INTERCEPTS[0:gamma_max], inter_ub)
                slope_s = SLOPE[0]

                if bx < BS_s:
                    num_iters = (BS_s - bx + num_aiv - 1) // num_aiv
                    for it in T.serial(num_iters):
                        b = bx + it * num_aiv
                        temp_raw = TEMPS[b]
                        is_greedy = GREEDY[b]
                        eff_temp = T.if_then_else(
                            is_greedy != T.uint8(0),
                            T.float32(1.0),
                            T.if_then_else(
                                temp_raw > T.float32(0.0),
                                temp_raw,
                                T.float32(1.0),
                            ),
                        )
                        inv_temp = T.float32(1.0) / eff_temp
                        prev_tok = T.alloc_var("int64")
                        raw_anchor = T.Cast("int64", ANCHOR_IDS[b])
                        prev_tok = T.max(
                            T.int64(0),
                            T.min(T.int64(vocab_size - 1), raw_anchor),
                        )
                        T.copy(UNIFORMS[b, 0:gamma_max], unif_ub)

                        for e in T.serial(G_s):
                            inter_e = inter_ub[e]
                            T.copy(HIDDEN[b, e, 0:rank], h_ub)
                            T.copy(PRED_TAB[prev_tok, 0:rank], a_ub)
                            T.copy(UNARY[b, e, 0:top_k], u_ub[0:top_k])
                            for c in T.serial(top_k):
                                raw_cid = T.Cast("int64", CAND_IDS[b, e, c])
                                safe_cid = T.max(
                                    T.int64(0),
                                    T.min(T.int64(vocab_size - 1), raw_cid),
                                )
                                cid_ub[c] = raw_cid
                                cand_out_ub[e, c] = raw_cid
                                T.copy(
                                    SUCC_TAB[safe_cid, 0:rank], b_ub[c, 0:rank]
                                )

                            with T.SimdVF():
                                m32 = S.pset(32, "PAT_ALL")
                                m16 = S.pset(16, "PAT_ALL")
                                if R_CHUNKS == 1:
                                    ae, ao = S.vld2(a_ub[0], "DINTLV_B16")
                                    he, ho = S.vld2(h_ub[0], "DINTLV_B16")
                                    ah0 = S.vcvt(
                                        S.vcvt(
                                            S.vmul(
                                                S.vcvt(ae, "float32", m16, part=0),
                                                S.vcvt(he, "float32", m16, part=0),
                                                m32,
                                            ),
                                            "bfloat16",
                                            m32,
                                        ),
                                        "float32",
                                        m32,
                                    )
                                    ah2 = S.vcvt(
                                        S.vcvt(
                                            S.vmul(
                                                S.vcvt(ae, "float32", m16, part=1),
                                                S.vcvt(he, "float32", m16, part=1),
                                                m32,
                                            ),
                                            "bfloat16",
                                            m32,
                                        ),
                                        "float32",
                                        m32,
                                    )
                                    ah1 = S.vcvt(
                                        S.vcvt(
                                            S.vmul(
                                                S.vcvt(ao, "float32", m16, part=0),
                                                S.vcvt(ho, "float32", m16, part=0),
                                                m32,
                                            ),
                                            "bfloat16",
                                            m32,
                                        ),
                                        "float32",
                                        m32,
                                    )
                                    ah3 = S.vcvt(
                                        S.vcvt(
                                            S.vmul(
                                                S.vcvt(ao, "float32", m16, part=1),
                                                S.vcvt(ho, "float32", m16, part=1),
                                                m32,
                                            ),
                                            "bfloat16",
                                            m32,
                                        ),
                                        "float32",
                                        m32,
                                    )
                                    for c in T.serial(top_k):
                                        be, bo = S.vld2(b_ub[c, 0], "DINTLV_B16")
                                        d0 = S.vmul(
                                            ah0,
                                            S.vcvt(be, "float32", m16, part=0),
                                            m32,
                                        )
                                        d1 = S.vmul(
                                            ah1,
                                            S.vcvt(bo, "float32", m16, part=0),
                                            m32,
                                        )
                                        d2 = S.vmul(
                                            ah2,
                                            S.vcvt(be, "float32", m16, part=1),
                                            m32,
                                        )
                                        d3 = S.vmul(
                                            ah3,
                                            S.vcvt(bo, "float32", m16, part=1),
                                            m32,
                                        )
                                        dot = S.vcadd(
                                            S.vadd(
                                                S.vadd(d0, d1, m32),
                                                S.vadd(d2, d3, m32),
                                                m32,
                                            ),
                                            m32,
                                        )
                                        dot_bf = S.vcvt(
                                            S.vcvt(dot, "bfloat16", m32),
                                            "float32",
                                            m32,
                                        )
                                        S.vsts(
                                            scores_ub[c], dot_bf, m32, "ONEPT_B32"
                                        )
                                else:
                                    for c in T.serial(top_k):
                                        acc = S.alloc_local((4,), "float32")
                                        acc[0] = S.vdup(
                                            T.float32(0.0), "float32", m32
                                        )
                                        acc[1] = S.vdup(
                                            T.float32(0.0), "float32", m32
                                        )
                                        acc[2] = S.vdup(
                                            T.float32(0.0), "float32", m32
                                        )
                                        acc[3] = S.vdup(
                                            T.float32(0.0), "float32", m32
                                        )
                                        for rc in T.serial(R_CHUNKS):
                                            off = rc * 256
                                            ae, ao = S.vld2(
                                                a_ub[off], "DINTLV_B16"
                                            )
                                            he, ho = S.vld2(
                                                h_ub[off], "DINTLV_B16"
                                            )
                                            be, bo = S.vld2(
                                                b_ub[c, off], "DINTLV_B16"
                                            )
                                            ah0 = S.vcvt(
                                                S.vcvt(
                                                    S.vmul(
                                                        S.vcvt(
                                                            ae, "float32", m16, part=0
                                                        ),
                                                        S.vcvt(
                                                            he, "float32", m16, part=0
                                                        ),
                                                        m32,
                                                    ),
                                                    "bfloat16",
                                                    m32,
                                                ),
                                                "float32",
                                                m32,
                                            )
                                            ah2 = S.vcvt(
                                                S.vcvt(
                                                    S.vmul(
                                                        S.vcvt(
                                                            ae, "float32", m16, part=1
                                                        ),
                                                        S.vcvt(
                                                            he, "float32", m16, part=1
                                                        ),
                                                        m32,
                                                    ),
                                                    "bfloat16",
                                                    m32,
                                                ),
                                                "float32",
                                                m32,
                                            )
                                            ah1 = S.vcvt(
                                                S.vcvt(
                                                    S.vmul(
                                                        S.vcvt(
                                                            ao, "float32", m16, part=0
                                                        ),
                                                        S.vcvt(
                                                            ho, "float32", m16, part=0
                                                        ),
                                                        m32,
                                                    ),
                                                    "bfloat16",
                                                    m32,
                                                ),
                                                "float32",
                                                m32,
                                            )
                                            ah3 = S.vcvt(
                                                S.vcvt(
                                                    S.vmul(
                                                        S.vcvt(
                                                            ao, "float32", m16, part=1
                                                        ),
                                                        S.vcvt(
                                                            ho, "float32", m16, part=1
                                                        ),
                                                        m32,
                                                    ),
                                                    "bfloat16",
                                                    m32,
                                                ),
                                                "float32",
                                                m32,
                                            )
                                            S.vmula(
                                                acc[0],
                                                ah0,
                                                S.vcvt(be, "float32", m16, part=0),
                                                m32,
                                            )
                                            S.vmula(
                                                acc[1],
                                                ah1,
                                                S.vcvt(bo, "float32", m16, part=0),
                                                m32,
                                            )
                                            S.vmula(
                                                acc[2],
                                                ah2,
                                                S.vcvt(be, "float32", m16, part=1),
                                                m32,
                                            )
                                            S.vmula(
                                                acc[3],
                                                ah3,
                                                S.vcvt(bo, "float32", m16, part=1),
                                                m32,
                                            )
                                        dot = S.vcadd(
                                            S.vadd(
                                                S.vadd(acc[0], acc[1], m32),
                                                S.vadd(acc[2], acc[3], m32),
                                                m32,
                                            ),
                                            m32,
                                        )
                                        dot_bf = S.vcvt(
                                            S.vcvt(dot, "bfloat16", m32),
                                            "float32",
                                            m32,
                                        )
                                        S.vsts(
                                            scores_ub[c], dot_bf, m32, "ONEPT_B32"
                                        )
                                S.mem_bar("VST_VLD")

                                m_k = S.pset(32, f"PAT_VL{top_k}")
                                dots_v = S.vld(scores_ub[0])
                                u_v = (
                                    S.vcvt(
                                        S.vld(u_ub[0], "UNPK_B16"),
                                        "float32",
                                        m32,
                                    )
                                    if unary_is_bf16
                                    else S.vld(u_ub[0])
                                )
                                s_v = S.vadd(u_v, dots_v, m_k)
                                sc_v = S.vmuls(s_v, inv_temp, m_k)
                                mx_raw = S.vcmax(sc_v, m_k)
                                mx_v = S.vdupv(mx_raw, m32)
                                is_mx = S.vcmp(sc_v, mx_v, m_k, "eq")
                                ci = S.vci(0, "int32")
                                big_i = S.vdup(T.int32(top_k + 8), "int32", m32)
                                top_idx_v = S.vcmin(
                                    S.vsel(ci, big_i, is_mx), m_k
                                )
                                top_dup = S.vdupv(top_idx_v, m32)
                                not_top = S.vcmp(ci, top_dup, m_k, "ne")

                                ex_v = S.vexp(
                                    S.vsub(sc_v, mx_v, m_k),
                                    m_k,
                                    precision="ftz_true",
                                )
                                sum_ex = S.vdupv(S.vcadd(ex_v, m_k), m32)
                                prob_v = S.vdiv(
                                    ex_v, sum_ex, m_k, precision="ftz_true"
                                )
                                S.vsts(probs_ub[0], prob_v, m_k, "NORM_B32")
                                S.vsts(scalar_i[0], top_idx_v, m32, "ONEPT_B32")

                                zero_v = S.vdup(T.float32(0.0), "float32", m32)
                                one_v = S.vdup(T.float32(1.0), "float32", m32)
                                rest_v = S.vdupv(
                                    S.vcadd(
                                        S.vsel(ex_v, zero_v, not_top), m_k
                                    ),
                                    m32,
                                )
                                pos_m = S.vcmps(
                                    rest_v, T.float32(0.0), m32, "gt"
                                )
                                safe_rest = S.vsel(rest_v, one_v, pos_m)
                                raw_feat = S.vneg(
                                    S.vln(safe_rest, m32, precision="ftz_true"),
                                    m32,
                                )
                                feat_clamped = S.vmins(
                                    S.vmaxs(raw_feat, T.float32(-40.0), m32),
                                    T.float32(40.0),
                                    m32,
                                )
                                feat_v = S.vsel(
                                    feat_clamped,
                                    S.vdup(T.float32(40.0), "float32", m32),
                                    pos_m,
                                )
                                z_v = S.vadds(
                                    S.vmuls(feat_v, slope_s, m32), inter_e, m32
                                )
                                conf_v = S.vdiv(
                                    one_v,
                                    S.vadd(
                                        one_v,
                                        S.vexp(
                                            S.vneg(z_v, m32),
                                            m32,
                                            precision="ftz_true",
                                        ),
                                        m32,
                                    ),
                                    m32,
                                    precision="ftz_true",
                                )
                                S.vsts(scalar_f[0], feat_v, m32, "ONEPT_B32")
                                S.vsts(scalar_f[1], conf_v, m32, "ONEPT_B32")

                            top_idx = T.max(
                                T.int32(0),
                                T.min(T.int32(top_k - 1), scalar_i[0]),
                            )
                            chosen = T.alloc_var("int32")
                            if is_greedy != T.uint8(0):
                                chosen = top_idx
                                for c in T.serial(top_k):
                                    q_out_ub[e, c] = T.if_then_else(
                                        c == chosen,
                                        T.float32(1.0),
                                        T.float32(0.0),
                                    )
                            else:
                                u_draw = unif_ub[e]
                                csum = T.alloc_var("float32")
                                ge_cnt = T.alloc_var("int32")
                                csum = T.float32(0.0)
                                ge_cnt = T.int32(0)
                                for c in T.serial(top_k):
                                    pc = probs_ub[c]
                                    q_out_ub[e, c] = pc
                                    csum = csum + pc
                                    if u_draw >= csum:
                                        ge_cnt = ge_cnt + T.int32(1)
                                chosen = T.min(ge_cnt, T.int32(top_k - 1))

                            chosen_tok = cid_ub[chosen]
                            tok_out_ub[e] = chosen_tok
                            prev_tok = T.max(
                                T.int64(0),
                                T.min(T.int64(vocab_size - 1), chosen_tok),
                            )
                            feat_out_ub[e] = scalar_f[0]
                            conf_out_ub[e] = scalar_f[1]

                        if G_s < gamma_max:
                            for e_pad in T.serial(gamma_max - G_s):
                                ep = G_s + e_pad
                                feat_out_ub[ep] = T.float32(0.0)
                                conf_out_ub[ep] = T.float32(0.0)
                                for c in T.serial(top_k):
                                    cand_out_ub[ep, c] = T.int64(0)
                                    q_out_ub[ep, c] = T.float32(0.0)

                        T.copy(tok_out_ub[0:G_s], TOKENS_OUT[b, 0:G_s])
                        T.copy(cand_out_ub, CAND_OUT[b, 0:gamma_max, 0:top_k])
                        T.copy(q_out_ub, Q_OUT[b, 0:gamma_max, 0:top_k])
                        T.copy(feat_out_ub, FEAT_OUT[b, 0:gamma_max])
                        T.copy(conf_out_ub, CONF_OUT[b, 0:gamma_max])

        return _compile_tl(main_selector_walk_conf, pass_cfg)

    @T.prim_func
    def main_selector_walk_noconf(
        PRED_TAB: T.Tensor((vocab_size, rank), "bfloat16"),
        SUCC_TAB: T.Tensor((vocab_size, rank), "bfloat16"),
        HIDDEN: T.Tensor((BS_dyn, G_dyn, rank), "bfloat16"),
        CAND_IDS: T.Tensor((BS_dyn, G_dyn, top_k), cand_dtype),
        UNARY: T.Tensor((BS_dyn, G_dyn, top_k), unary_dtype),
        ANCHOR_IDS: T.Tensor((BS_dyn,), anchor_dtype),
        UNIFORMS: T.Tensor((BS_dyn, gamma_max), "float32"),
        TEMPS: T.Tensor((BS_dyn,), "float32"),
        GREEDY: T.Tensor((BS_dyn,), "uint8"),
        TOKENS_OUT: T.Tensor((BS_dyn, G_dyn), "int64"),
        CAND_OUT: T.Tensor((BS_dyn, gamma_max, top_k), "int64"),
        Q_OUT: T.Tensor((BS_dyn, gamma_max, top_k), "float32"),
        BS_s: T.int32,
        G_s: T.int32,
    ):
        with T.Kernel(num_aiv) as bx:
            h_ub = T.alloc_shared((rank,), "bfloat16")
            a_ub = T.alloc_shared((rank,), "bfloat16")
            b_ub = T.alloc_shared((top_k, rank), "bfloat16")
            cid_ub = T.alloc_shared((top_k,), "int64")
            u_ub = T.alloc_shared((VL,), unary_dtype)
            scores_ub = T.alloc_shared((VL,), "float32")
            probs_ub = T.alloc_shared((VL,), "float32")
            unif_ub = T.alloc_shared((gamma_max,), "float32")
            tok_out_ub = T.alloc_shared((gamma_max,), "int64")
            cand_out_ub = T.alloc_shared((gamma_max, top_k), "int64")
            q_out_ub = T.alloc_shared((gamma_max, top_k), "float32")
            scalar_i = T.alloc_shared((8,), "int32")

            if bx < BS_s:
                num_iters = (BS_s - bx + num_aiv - 1) // num_aiv
                for it in T.serial(num_iters):
                    b = bx + it * num_aiv
                    temp_raw = TEMPS[b]
                    is_greedy = GREEDY[b]
                    eff_temp = T.if_then_else(
                        is_greedy != T.uint8(0),
                        T.float32(1.0),
                        T.if_then_else(
                            temp_raw > T.float32(0.0), temp_raw, T.float32(1.0)
                        ),
                    )
                    inv_temp = T.float32(1.0) / eff_temp
                    prev_tok = T.alloc_var("int64")
                    raw_anchor = T.Cast("int64", ANCHOR_IDS[b])
                    prev_tok = T.max(
                        T.int64(0),
                        T.min(T.int64(vocab_size - 1), raw_anchor),
                    )
                    T.copy(UNIFORMS[b, 0:gamma_max], unif_ub)

                    for e in T.serial(G_s):
                        T.copy(HIDDEN[b, e, 0:rank], h_ub)
                        T.copy(PRED_TAB[prev_tok, 0:rank], a_ub)
                        T.copy(UNARY[b, e, 0:top_k], u_ub[0:top_k])
                        for c in T.serial(top_k):
                            raw_cid = T.Cast("int64", CAND_IDS[b, e, c])
                            safe_cid = T.max(
                                T.int64(0),
                                T.min(T.int64(vocab_size - 1), raw_cid),
                            )
                            cid_ub[c] = raw_cid
                            cand_out_ub[e, c] = raw_cid
                            T.copy(SUCC_TAB[safe_cid, 0:rank], b_ub[c, 0:rank])

                        with T.SimdVF():
                            m32 = S.pset(32, "PAT_ALL")
                            m16 = S.pset(16, "PAT_ALL")
                            if R_CHUNKS == 1:
                                ae, ao = S.vld2(a_ub[0], "DINTLV_B16")
                                he, ho = S.vld2(h_ub[0], "DINTLV_B16")
                                ah0 = S.vcvt(
                                    S.vcvt(
                                        S.vmul(
                                            S.vcvt(ae, "float32", m16, part=0),
                                            S.vcvt(he, "float32", m16, part=0),
                                            m32,
                                        ),
                                        "bfloat16",
                                        m32,
                                    ),
                                    "float32",
                                    m32,
                                )
                                ah2 = S.vcvt(
                                    S.vcvt(
                                        S.vmul(
                                            S.vcvt(ae, "float32", m16, part=1),
                                            S.vcvt(he, "float32", m16, part=1),
                                            m32,
                                        ),
                                        "bfloat16",
                                        m32,
                                    ),
                                    "float32",
                                    m32,
                                )
                                ah1 = S.vcvt(
                                    S.vcvt(
                                        S.vmul(
                                            S.vcvt(ao, "float32", m16, part=0),
                                            S.vcvt(ho, "float32", m16, part=0),
                                            m32,
                                        ),
                                        "bfloat16",
                                        m32,
                                    ),
                                    "float32",
                                    m32,
                                )
                                ah3 = S.vcvt(
                                    S.vcvt(
                                        S.vmul(
                                            S.vcvt(ao, "float32", m16, part=1),
                                            S.vcvt(ho, "float32", m16, part=1),
                                            m32,
                                        ),
                                        "bfloat16",
                                        m32,
                                    ),
                                    "float32",
                                    m32,
                                )
                                for c in T.serial(top_k):
                                    be, bo = S.vld2(b_ub[c, 0], "DINTLV_B16")
                                    d0 = S.vmul(
                                        ah0,
                                        S.vcvt(be, "float32", m16, part=0),
                                        m32,
                                    )
                                    d1 = S.vmul(
                                        ah1,
                                        S.vcvt(bo, "float32", m16, part=0),
                                        m32,
                                    )
                                    d2 = S.vmul(
                                        ah2,
                                        S.vcvt(be, "float32", m16, part=1),
                                        m32,
                                    )
                                    d3 = S.vmul(
                                        ah3,
                                        S.vcvt(bo, "float32", m16, part=1),
                                        m32,
                                    )
                                    dot = S.vcadd(
                                        S.vadd(
                                            S.vadd(d0, d1, m32),
                                            S.vadd(d2, d3, m32),
                                            m32,
                                        ),
                                        m32,
                                    )
                                    dot_bf = S.vcvt(
                                        S.vcvt(dot, "bfloat16", m32),
                                        "float32",
                                        m32,
                                    )
                                    S.vsts(
                                        scores_ub[c], dot_bf, m32, "ONEPT_B32"
                                    )
                            else:
                                for c in T.serial(top_k):
                                    acc = S.alloc_local((4,), "float32")
                                    acc[0] = S.vdup(
                                        T.float32(0.0), "float32", m32
                                    )
                                    acc[1] = S.vdup(
                                        T.float32(0.0), "float32", m32
                                    )
                                    acc[2] = S.vdup(
                                        T.float32(0.0), "float32", m32
                                    )
                                    acc[3] = S.vdup(
                                        T.float32(0.0), "float32", m32
                                    )
                                    for rc in T.serial(R_CHUNKS):
                                        off = rc * 256
                                        ae, ao = S.vld2(a_ub[off], "DINTLV_B16")
                                        he, ho = S.vld2(h_ub[off], "DINTLV_B16")
                                        be, bo = S.vld2(
                                            b_ub[c, off], "DINTLV_B16"
                                        )
                                        ah0 = S.vcvt(
                                            S.vcvt(
                                                S.vmul(
                                                    S.vcvt(
                                                        ae, "float32", m16, part=0
                                                    ),
                                                    S.vcvt(
                                                        he, "float32", m16, part=0
                                                    ),
                                                    m32,
                                                ),
                                                "bfloat16",
                                                m32,
                                            ),
                                            "float32",
                                            m32,
                                        )
                                        ah2 = S.vcvt(
                                            S.vcvt(
                                                S.vmul(
                                                    S.vcvt(
                                                        ae, "float32", m16, part=1
                                                    ),
                                                    S.vcvt(
                                                        he, "float32", m16, part=1
                                                    ),
                                                    m32,
                                                ),
                                                "bfloat16",
                                                m32,
                                            ),
                                            "float32",
                                            m32,
                                        )
                                        ah1 = S.vcvt(
                                            S.vcvt(
                                                S.vmul(
                                                    S.vcvt(
                                                        ao, "float32", m16, part=0
                                                    ),
                                                    S.vcvt(
                                                        ho, "float32", m16, part=0
                                                    ),
                                                    m32,
                                                ),
                                                "bfloat16",
                                                m32,
                                            ),
                                            "float32",
                                            m32,
                                        )
                                        ah3 = S.vcvt(
                                            S.vcvt(
                                                S.vmul(
                                                    S.vcvt(
                                                        ao, "float32", m16, part=1
                                                    ),
                                                    S.vcvt(
                                                        ho, "float32", m16, part=1
                                                    ),
                                                    m32,
                                                ),
                                                "bfloat16",
                                                m32,
                                            ),
                                            "float32",
                                            m32,
                                        )
                                        S.vmula(
                                            acc[0],
                                            ah0,
                                            S.vcvt(be, "float32", m16, part=0),
                                            m32,
                                        )
                                        S.vmula(
                                            acc[1],
                                            ah1,
                                            S.vcvt(bo, "float32", m16, part=0),
                                            m32,
                                        )
                                        S.vmula(
                                            acc[2],
                                            ah2,
                                            S.vcvt(be, "float32", m16, part=1),
                                            m32,
                                        )
                                        S.vmula(
                                            acc[3],
                                            ah3,
                                            S.vcvt(bo, "float32", m16, part=1),
                                            m32,
                                        )
                                    dot = S.vcadd(
                                        S.vadd(
                                            S.vadd(acc[0], acc[1], m32),
                                            S.vadd(acc[2], acc[3], m32),
                                            m32,
                                        ),
                                        m32,
                                    )
                                    dot_bf = S.vcvt(
                                        S.vcvt(dot, "bfloat16", m32),
                                        "float32",
                                        m32,
                                    )
                                    S.vsts(
                                        scores_ub[c], dot_bf, m32, "ONEPT_B32"
                                    )
                            S.mem_bar("VST_VLD")

                            m_k = S.pset(32, f"PAT_VL{top_k}")
                            dots_v = S.vld(scores_ub[0])
                            u_v = (
                                S.vcvt(
                                    S.vld(u_ub[0], "UNPK_B16"), "float32", m32
                                )
                                if unary_is_bf16
                                else S.vld(u_ub[0])
                            )
                            s_v = S.vadd(u_v, dots_v, m_k)
                            sc_v = S.vmuls(s_v, inv_temp, m_k)
                            mx_raw = S.vcmax(sc_v, m_k)
                            mx_v = S.vdupv(mx_raw, m32)
                            is_mx = S.vcmp(sc_v, mx_v, m_k, "eq")
                            ci = S.vci(0, "int32")
                            big_i = S.vdup(T.int32(top_k + 8), "int32", m32)
                            top_idx_v = S.vcmin(S.vsel(ci, big_i, is_mx), m_k)
                            ex_v = S.vexp(
                                S.vsub(sc_v, mx_v, m_k),
                                m_k,
                                precision="ftz_true",
                            )
                            sum_ex = S.vdupv(S.vcadd(ex_v, m_k), m32)
                            prob_v = S.vdiv(
                                ex_v, sum_ex, m_k, precision="ftz_true"
                            )
                            S.vsts(probs_ub[0], prob_v, m_k, "NORM_B32")
                            S.vsts(scalar_i[0], top_idx_v, m32, "ONEPT_B32")

                        top_idx = T.max(
                            T.int32(0), T.min(T.int32(top_k - 1), scalar_i[0])
                        )
                        chosen = T.alloc_var("int32")
                        if is_greedy != T.uint8(0):
                            chosen = top_idx
                            for c in T.serial(top_k):
                                q_out_ub[e, c] = T.if_then_else(
                                    c == chosen, T.float32(1.0), T.float32(0.0)
                                )
                        else:
                            u_draw = unif_ub[e]
                            csum = T.alloc_var("float32")
                            ge_cnt = T.alloc_var("int32")
                            csum = T.float32(0.0)
                            ge_cnt = T.int32(0)
                            for c in T.serial(top_k):
                                pc = probs_ub[c]
                                q_out_ub[e, c] = pc
                                csum = csum + pc
                                if u_draw >= csum:
                                    ge_cnt = ge_cnt + T.int32(1)
                            chosen = T.min(ge_cnt, T.int32(top_k - 1))

                        chosen_tok = cid_ub[chosen]
                        tok_out_ub[e] = chosen_tok
                        prev_tok = T.max(
                            T.int64(0),
                            T.min(T.int64(vocab_size - 1), chosen_tok),
                        )

                    if G_s < gamma_max:
                        for e_pad in T.serial(gamma_max - G_s):
                            ep = G_s + e_pad
                            for c in T.serial(top_k):
                                cand_out_ub[ep, c] = T.int64(0)
                                q_out_ub[ep, c] = T.float32(0.0)

                    T.copy(tok_out_ub[0:G_s], TOKENS_OUT[b, 0:G_s])
                    T.copy(cand_out_ub, CAND_OUT[b, 0:gamma_max, 0:top_k])
                    T.copy(q_out_ub, Q_OUT[b, 0:gamma_max, 0:top_k])

    return _compile_tl(main_selector_walk_noconf, pass_cfg)


def fused_dflash_selector_walk_and_confidence(
    *,
    predecessor_codebook: torch.Tensor,
    successor_codebook: torch.Tensor,
    hidden_proj: torch.Tensor,
    candidate_ids: torch.Tensor,
    unary_logits: torch.Tensor,
    anchor_token_ids: torch.Tensor,
    uniforms: torch.Tensor,
    temperatures: torch.Tensor,
    greedy_mask: torch.Tensor,
    tokens_out: torch.Tensor,
    candidate_out: torch.Tensor,
    q_out: torch.Tensor,
    slope: Optional[torch.Tensor] = None,
    intercepts: Optional[torch.Tensor] = None,
    features_out: Optional[torch.Tensor] = None,
    confidence_out: Optional[torch.Tensor] = None,
) -> bool:
    """On-the-fly single-path CandidateSelector walk + online acceptance prediction.

    Writes directly into capture-stable pre-allocated ``tokens_out [bs, G]``,
    ``candidate_out [bs, gamma_max, K]``, ``q_out [bs, gamma_max, K]``, and
    (when ``slope`` is provided) ``features_out / confidence_out [bs, gamma_max]``.
    Zero-pads slots ``[G, gamma_max)`` in place when adaptive width narrows ``G``.
    """
    if not is_tilelang_ascend_available():
        return False
    if (
        predecessor_codebook.ndim != 2
        or successor_codebook.ndim != 2
        or predecessor_codebook.shape != successor_codebook.shape
        or predecessor_codebook.dtype != torch.bfloat16
        or successor_codebook.dtype != torch.bfloat16
        or not predecessor_codebook.is_contiguous()
        or not successor_codebook.is_contiguous()
    ):
        return False
    vocab_size, rank = predecessor_codebook.shape
    if rank == 0 or rank % 256 != 0 or rank > 1024:
        return False
    if (
        hidden_proj.ndim != 3
        or candidate_ids.ndim != 3
        or unary_logits.ndim != 3
        or hidden_proj.dtype != torch.bfloat16
        or not hidden_proj.is_contiguous()
        or not candidate_ids.is_contiguous()
        or not unary_logits.is_contiguous()
    ):
        return False
    bs, active_gamma, h_rank = hidden_proj.shape
    _, _, top_k = candidate_ids.shape
    if (
        bs == 0
        or active_gamma <= 0
        or h_rank != rank
        or top_k not in (8, 16, 32)
        or candidate_ids.shape != (bs, active_gamma, top_k)
        or unary_logits.shape != (bs, active_gamma, top_k)
    ):
        return False
    gamma_max = int(candidate_out.shape[1])
    if active_gamma > gamma_max or gamma_max > 64:
        return False
    cand_dtype = _torch_int_dtype_name(candidate_ids)
    anchor_flat = anchor_token_ids.reshape(-1)
    anchor_dtype = _torch_int_dtype_name(anchor_flat)
    unary_dtype = _torch_float_dtype_name(unary_logits)
    if (
        cand_dtype is None
        or anchor_dtype is None
        or unary_dtype is None
        or not anchor_flat.is_contiguous()
        or anchor_flat.shape != (bs,)
        or uniforms.shape != (bs, gamma_max)
        or uniforms.dtype != torch.float32
        or not uniforms.is_contiguous()
        or temperatures.shape != (bs,)
        or temperatures.dtype != torch.float32
        or not temperatures.is_contiguous()
        or greedy_mask.shape != (bs,)
        or greedy_mask.dtype != torch.bool
        or not greedy_mask.is_contiguous()
        or tokens_out.shape != (bs, active_gamma)
        or tokens_out.dtype != torch.int64
        or not tokens_out.is_contiguous()
        or candidate_out.shape != (bs, gamma_max, top_k)
        or candidate_out.dtype != torch.int64
        or not candidate_out.is_contiguous()
        or q_out.shape != (bs, gamma_max, top_k)
        or q_out.dtype != torch.float32
        or not q_out.is_contiguous()
    ):
        return False

    with_confidence = (
        slope is not None
        and intercepts is not None
        and features_out is not None
        and confidence_out is not None
    )
    if with_confidence:
        if (
            slope.numel() < 1
            or slope.dtype != torch.float32
            or not slope.is_contiguous()
            or intercepts.ndim != 1
            or intercepts.numel() < gamma_max
            or intercepts.dtype != torch.float32
            or not intercepts.is_contiguous()
            or features_out.shape != (bs, gamma_max)
            or features_out.dtype != torch.float32
            or not features_out.is_contiguous()
            or confidence_out.shape != (bs, gamma_max)
            or confidence_out.dtype != torch.float32
            or not confidence_out.is_contiguous()
        ):
            return False

    num_aiv = _get_num_aiv(hidden_proj)
    kernel = _compile_dflash_selector_walk(
        num_aiv,
        vocab_size,
        rank,
        top_k,
        gamma_max,
        cand_dtype,
        anchor_dtype,
        unary_dtype,
        with_confidence,
    )
    greedy_u8 = greedy_mask.view(torch.uint8)
    if with_confidence:
        kernel(
            predecessor_codebook,
            successor_codebook,
            hidden_proj,
            candidate_ids,
            unary_logits,
            anchor_flat,
            uniforms,
            temperatures,
            greedy_u8,
            slope.reshape(1),
            intercepts[:gamma_max],
            tokens_out,
            candidate_out,
            q_out,
            features_out,
            confidence_out,
            int(bs),
            int(active_gamma),
        )
    else:
        kernel(
            predecessor_codebook,
            successor_codebook,
            hidden_proj,
            candidate_ids,
            unary_logits,
            anchor_flat,
            uniforms,
            temperatures,
            greedy_u8,
            tokens_out,
            candidate_out,
            q_out,
            int(bs),
            int(active_gamma),
        )
    return True


# ---------------------------------------------------------------------------
# Wave 4A: Single-Pass Streaming BF16 Softcap + Temperature LogSumExp
# ---------------------------------------------------------------------------


@lru_cache(None)
def _compile_bf16_softcap_lse(
    num_aiv: int,
    v_pad: int,
    v_valid: int,
    tile: int = 8192,
    use_softcap: bool = True,
):
    """Single-pass streaming ``logsumexp(f(X) / T, dim=-1)`` over BF16 logits.

    Uses a caller-supplied per-row shifted maximum ``ROW_MAX`` (typically from
    ``topk_logits[:, 0]``) so each row reads ``X[row, :v_valid]`` from HBM
    exactly once with 256-elem ``DINTLV_B16`` + double-buffered ``T.Pipelined``
    and allocates zero ``[R, V]`` FP32 intermediates.
    """
    VL = _VL
    FULL_TILES = v_valid // tile
    TAIL = v_valid % tile
    TILE_V256 = tile // 256
    TILE_REM64 = (tile % 256) // VL
    TAIL_V256 = TAIL // 256
    TAIL_REM64 = (TAIL % 256) // VL
    NUM_TILES = FULL_TILES + (1 if TAIL > 0 else 0)
    pass_cfg = {"tl.enable_fast_math": True}
    R_dyn = T.dynamic("R")

    if use_softcap:

        @T.prim_func
        def main_bf16_softcap_lse(
            X: T.Tensor((R_dyn, v_pad), "bfloat16"),
            INV_TEMPS: T.Tensor((R_dyn,), "float32"),
            ROW_MAX: T.Tensor((R_dyn,), "float32"),
            OUT_LSE: T.Tensor((R_dyn,), "float32"),
            R_s: T.int32,
            scale_div_cap_s: T.float32,
            cap_s: T.float32,
        ):
            with T.Kernel(num_aiv) as bx:
                x_ub = T.alloc_shared((tile,), "bfloat16")
                sum_ub = T.alloc_shared((8,), "float32")
                out_ub = T.alloc_shared((8,), "float32")
                T.annotate_buffer_versions({x_ub: 2})

                if bx < R_s:
                    num_iters = (R_s - bx + num_aiv - 1) // num_aiv
                    for it in T.serial(num_iters):
                        row = bx + it * num_aiv
                        inv_t = INV_TEMPS[row]
                        rmax = ROW_MAX[row]
                        row_sum = T.alloc_var("float32")
                        row_sum = T.float32(0.0)
                        for ti in T.Pipelined(NUM_TILES, num_stages=2):
                            col0 = ti * tile
                            if ti < FULL_TILES:
                                T.copy(X[row, col0 : col0 + tile], x_ub)
                            else:
                                T.copy(X[row, col0 : col0 + TAIL], x_ub[0:TAIL])
                            with T.SimdVF():
                                m32 = S.pset(32, "PAT_ALL")
                                m16 = S.pset(16, "PAT_ALL")
                                one_v = S.vdup(T.float32(1.0), "float32", m32)
                                zero_v = S.vdup(T.float32(0.0), "float32", m32)
                                inv_t_v = S.vdup(inv_t, "float32", m32)
                                rmax_v = S.vdup(rmax, "float32", m32)
                                acc = S.alloc_local((4,), "float32")
                                acc[0] = zero_v
                                acc[1] = zero_v
                                acc[2] = zero_v
                                acc[3] = zero_v
                                if ti < FULL_TILES:
                                    for k in T.serial(TILE_V256):
                                        xe, xo = S.vld2(
                                            x_ub[k * 256], "DINTLV_B16"
                                        )
                                        for j_idx, xv in (
                                            (0, S.vcvt(xe, "float32", m16, part=0)),
                                            (2, S.vcvt(xe, "float32", m16, part=1)),
                                            (1, S.vcvt(xo, "float32", m16, part=0)),
                                            (3, S.vcvt(xo, "float32", m16, part=1)),
                                        ):
                                            u = S.vmuls(xv, scale_div_cap_s, m32)
                                            e = S.vexp(
                                                S.vmuls(
                                                    S.vabs(u, m32),
                                                    T.float32(-2.0),
                                                    m32,
                                                ),
                                                m32,
                                                precision="ftz_true",
                                            )
                                            ta = S.vdiv(
                                                S.vsub(one_v, e, m32),
                                                S.vadd(one_v, e, m32),
                                                m32,
                                                precision="ftz_true",
                                            )
                                            t = S.vsel(
                                                ta,
                                                S.vneg(ta, m32),
                                                S.vcmps(u, T.float32(0.0), m32, "ge"),
                                            )
                                            fv = S.vmuls(t, cap_s, m32)
                                            diff = S.vmins(
                                                S.vsub(
                                                    S.vmul(fv, inv_t_v, m32),
                                                    rmax_v,
                                                    m32,
                                                ),
                                                T.float32(20.0),
                                                m32,
                                            )
                                            acc[j_idx] = S.vadd(
                                                acc[j_idx],
                                                S.vexp(diff, m32, precision="ftz_true"),
                                                m32,
                                            )
                                    for kr in T.serial(TILE_REM64):
                                        xv = S.vcvt(
                                            S.vld(
                                                x_ub[TILE_V256 * 256 + kr * VL],
                                                "UNPK_B16",
                                            ),
                                            "float32",
                                            m32,
                                        )
                                        u = S.vmuls(xv, scale_div_cap_s, m32)
                                        e = S.vexp(
                                            S.vmuls(
                                                S.vabs(u, m32),
                                                T.float32(-2.0),
                                                m32,
                                            ),
                                            m32,
                                            precision="ftz_true",
                                        )
                                        ta = S.vdiv(
                                            S.vsub(one_v, e, m32),
                                            S.vadd(one_v, e, m32),
                                            m32,
                                            precision="ftz_true",
                                        )
                                        t = S.vsel(
                                            ta,
                                            S.vneg(ta, m32),
                                            S.vcmps(u, T.float32(0.0), m32, "ge"),
                                        )
                                        fv = S.vmuls(t, cap_s, m32)
                                        diff = S.vmins(
                                            S.vsub(
                                                S.vmul(fv, inv_t_v, m32),
                                                rmax_v,
                                                m32,
                                            ),
                                            T.float32(20.0),
                                            m32,
                                        )
                                        acc[0] = S.vadd(
                                            acc[0],
                                            S.vexp(diff, m32, precision="ftz_true"),
                                            m32,
                                        )
                                else:
                                    for k in T.serial(TAIL_V256):
                                        xe, xo = S.vld2(
                                            x_ub[k * 256], "DINTLV_B16"
                                        )
                                        for j_idx, xv in (
                                            (0, S.vcvt(xe, "float32", m16, part=0)),
                                            (2, S.vcvt(xe, "float32", m16, part=1)),
                                            (1, S.vcvt(xo, "float32", m16, part=0)),
                                            (3, S.vcvt(xo, "float32", m16, part=1)),
                                        ):
                                            u = S.vmuls(xv, scale_div_cap_s, m32)
                                            e = S.vexp(
                                                S.vmuls(
                                                    S.vabs(u, m32),
                                                    T.float32(-2.0),
                                                    m32,
                                                ),
                                                m32,
                                                precision="ftz_true",
                                            )
                                            ta = S.vdiv(
                                                S.vsub(one_v, e, m32),
                                                S.vadd(one_v, e, m32),
                                                m32,
                                                precision="ftz_true",
                                            )
                                            t = S.vsel(
                                                ta,
                                                S.vneg(ta, m32),
                                                S.vcmps(u, T.float32(0.0), m32, "ge"),
                                            )
                                            fv = S.vmuls(t, cap_s, m32)
                                            diff = S.vmins(
                                                S.vsub(
                                                    S.vmul(fv, inv_t_v, m32),
                                                    rmax_v,
                                                    m32,
                                                ),
                                                T.float32(20.0),
                                                m32,
                                            )
                                            acc[j_idx] = S.vadd(
                                                acc[j_idx],
                                                S.vexp(diff, m32, precision="ftz_true"),
                                                m32,
                                            )
                                    for kr in T.serial(TAIL_REM64):
                                        xv = S.vcvt(
                                            S.vld(
                                                x_ub[TAIL_V256 * 256 + kr * VL],
                                                "UNPK_B16",
                                            ),
                                            "float32",
                                            m32,
                                        )
                                        u = S.vmuls(xv, scale_div_cap_s, m32)
                                        e = S.vexp(
                                            S.vmuls(
                                                S.vabs(u, m32),
                                                T.float32(-2.0),
                                                m32,
                                            ),
                                            m32,
                                            precision="ftz_true",
                                        )
                                        ta = S.vdiv(
                                            S.vsub(one_v, e, m32),
                                            S.vadd(one_v, e, m32),
                                            m32,
                                            precision="ftz_true",
                                        )
                                        t = S.vsel(
                                            ta,
                                            S.vneg(ta, m32),
                                            S.vcmps(u, T.float32(0.0), m32, "ge"),
                                        )
                                        fv = S.vmuls(t, cap_s, m32)
                                        diff = S.vmins(
                                            S.vsub(
                                                S.vmul(fv, inv_t_v, m32),
                                                rmax_v,
                                                m32,
                                            ),
                                            T.float32(20.0),
                                            m32,
                                        )
                                        acc[0] = S.vadd(
                                            acc[0],
                                            S.vexp(diff, m32, precision="ftz_true"),
                                            m32,
                                        )
                                s_tile = S.vcadd(
                                    S.vadd(
                                        S.vadd(acc[0], acc[1], m32),
                                        S.vadd(acc[2], acc[3], m32),
                                        m32,
                                    ),
                                    m32,
                                )
                                S.vsts(sum_ub[0], s_tile, m32, "ONEPT_B32")
                            row_sum = row_sum + sum_ub[0]
                        with T.SimdVF():
                            m32 = S.pset(32, "PAT_ALL")
                            s_v = S.vmaxs(
                                S.vdup(row_sum, "float32", m32),
                                T.float32(1e-38),
                                m32,
                            )
                            lse_v = S.vadds(
                                S.vln(s_v, m32, precision="ftz_true"),
                                rmax,
                                m32,
                            )
                            S.vsts(out_ub[0], lse_v, m32, "ONEPT_B32")
                        T.copy(out_ub[0:1], OUT_LSE[row : row + 1])

        return _compile_tl(main_bf16_softcap_lse, pass_cfg)

    @T.prim_func
    def main_bf16_plain_lse(
        X: T.Tensor((R_dyn, v_pad), "bfloat16"),
        INV_TEMPS: T.Tensor((R_dyn,), "float32"),
        ROW_MAX: T.Tensor((R_dyn,), "float32"),
        OUT_LSE: T.Tensor((R_dyn,), "float32"),
        R_s: T.int32,
        scale_s: T.float32,
    ):
        with T.Kernel(num_aiv) as bx:
            x_ub = T.alloc_shared((tile,), "bfloat16")
            sum_ub = T.alloc_shared((8,), "float32")
            out_ub = T.alloc_shared((8,), "float32")
            T.annotate_buffer_versions({x_ub: 2})

            if bx < R_s:
                num_iters = (R_s - bx + num_aiv - 1) // num_aiv
                for it in T.serial(num_iters):
                    row = bx + it * num_aiv
                    eff_scale = INV_TEMPS[row] * scale_s
                    rmax = ROW_MAX[row]
                    row_sum = T.alloc_var("float32")
                    row_sum = T.float32(0.0)
                    for ti in T.Pipelined(NUM_TILES, num_stages=2):
                        col0 = ti * tile
                        if ti < FULL_TILES:
                            T.copy(X[row, col0 : col0 + tile], x_ub)
                        else:
                            T.copy(X[row, col0 : col0 + TAIL], x_ub[0:TAIL])
                        with T.SimdVF():
                            m32 = S.pset(32, "PAT_ALL")
                            m16 = S.pset(16, "PAT_ALL")
                            zero_v = S.vdup(T.float32(0.0), "float32", m32)
                            sc_v = S.vdup(eff_scale, "float32", m32)
                            rmax_v = S.vdup(rmax, "float32", m32)
                            acc = S.alloc_local((4,), "float32")
                            acc[0] = zero_v
                            acc[1] = zero_v
                            acc[2] = zero_v
                            acc[3] = zero_v
                            if ti < FULL_TILES:
                                for k in T.serial(TILE_V256):
                                    xe, xo = S.vld2(x_ub[k * 256], "DINTLV_B16")
                                    for j_idx, xv in (
                                        (0, S.vcvt(xe, "float32", m16, part=0)),
                                        (2, S.vcvt(xe, "float32", m16, part=1)),
                                        (1, S.vcvt(xo, "float32", m16, part=0)),
                                        (3, S.vcvt(xo, "float32", m16, part=1)),
                                    ):
                                        diff = S.vmins(
                                            S.vsub(S.vmul(xv, sc_v, m32), rmax_v, m32),
                                            T.float32(20.0),
                                            m32,
                                        )
                                        acc[j_idx] = S.vadd(
                                            acc[j_idx],
                                            S.vexp(diff, m32, precision="ftz_true"),
                                            m32,
                                        )
                                for kr in T.serial(TILE_REM64):
                                    xv = S.vcvt(
                                        S.vld(
                                            x_ub[TILE_V256 * 256 + kr * VL],
                                            "UNPK_B16",
                                        ),
                                        "float32",
                                        m32,
                                    )
                                    diff = S.vmins(
                                        S.vsub(S.vmul(xv, sc_v, m32), rmax_v, m32),
                                        T.float32(20.0),
                                        m32,
                                    )
                                    acc[0] = S.vadd(
                                        acc[0],
                                        S.vexp(diff, m32, precision="ftz_true"),
                                        m32,
                                    )
                            else:
                                for k in T.serial(TAIL_V256):
                                    xe, xo = S.vld2(x_ub[k * 256], "DINTLV_B16")
                                    for j_idx, xv in (
                                        (0, S.vcvt(xe, "float32", m16, part=0)),
                                        (2, S.vcvt(xe, "float32", m16, part=1)),
                                        (1, S.vcvt(xo, "float32", m16, part=0)),
                                        (3, S.vcvt(xo, "float32", m16, part=1)),
                                    ):
                                        diff = S.vmins(
                                            S.vsub(S.vmul(xv, sc_v, m32), rmax_v, m32),
                                            T.float32(20.0),
                                            m32,
                                        )
                                        acc[j_idx] = S.vadd(
                                            acc[j_idx],
                                            S.vexp(diff, m32, precision="ftz_true"),
                                            m32,
                                        )
                                for kr in T.serial(TAIL_REM64):
                                    xv = S.vcvt(
                                        S.vld(
                                            x_ub[TAIL_V256 * 256 + kr * VL],
                                            "UNPK_B16",
                                        ),
                                        "float32",
                                        m32,
                                    )
                                    diff = S.vmins(
                                        S.vsub(S.vmul(xv, sc_v, m32), rmax_v, m32),
                                        T.float32(20.0),
                                        m32,
                                    )
                                    acc[0] = S.vadd(
                                        acc[0],
                                        S.vexp(diff, m32, precision="ftz_true"),
                                        m32,
                                    )
                            s_tile = S.vcadd(
                                S.vadd(
                                    S.vadd(acc[0], acc[1], m32),
                                    S.vadd(acc[2], acc[3], m32),
                                    m32,
                                ),
                                m32,
                            )
                            S.vsts(sum_ub[0], s_tile, m32, "ONEPT_B32")
                        row_sum = row_sum + sum_ub[0]
                    with T.SimdVF():
                        m32 = S.pset(32, "PAT_ALL")
                        s_v = S.vmaxs(
                            S.vdup(row_sum, "float32", m32),
                            T.float32(1e-38),
                            m32,
                        )
                        lse_v = S.vadds(
                            S.vln(s_v, m32, precision="ftz_true"),
                            rmax,
                            m32,
                        )
                        S.vsts(out_ub[0], lse_v, m32, "ONEPT_B32")
                    T.copy(out_ub[0:1], OUT_LSE[row : row + 1])

    return _compile_tl(main_bf16_plain_lse, pass_cfg)


def fused_bf16_softcap_lse(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    valid_vocab: int,
    logit_scale: Optional[float] = None,
    softcap: Optional[float] = None,
    row_max: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Single-pass streaming ``logsumexp(softcap(logits * scale) / temp)`` on BF16.

    Avoids materializing a full ``[R, V]`` FP32 tensor when computing exact
    joint ``top_k + top_p`` probability mass adjustment on Ascend 950.
    """
    if not is_tilelang_ascend_available():
        return None
    if (
        logits.ndim != 2
        or logits.dtype != torch.bfloat16
        or not logits.is_contiguous()
    ):
        return None
    rows, v_pad = logits.shape
    if (
        rows == 0
        or valid_vocab <= 0
        or valid_vocab > v_pad
        or valid_vocab % _VL != 0
    ):
        return None
    scale = 1.0 if logit_scale is None else float(logit_scale)
    if scale <= 0.0:
        return None
    use_softcap = softcap is not None and float(softcap) > 0.0
    temps = temperatures.reshape(-1).to(device=logits.device, dtype=torch.float32)
    if temps.shape != (rows,):
        return None
    inv_temps = (1.0 / temps.clamp_min(1e-5)).contiguous()
    if row_max is not None:
        rmax = row_max.reshape(-1).to(device=logits.device, dtype=torch.float32).contiguous()
        if rmax.shape != (rows,):
            return None
    else:
        raw_max = logits[:, :valid_vocab].amax(dim=-1).float() * scale
        if use_softcap:
            cap_f = float(softcap)
            raw_max = cap_f * torch.tanh(raw_max / cap_f)
        rmax = (raw_max * inv_temps).contiguous()
    tile = 8192 if valid_vocab >= 8192 else (4096 if valid_vocab >= 4096 else _VL)
    num_aiv = _get_num_aiv(logits)
    out_lse = torch.empty((rows,), dtype=torch.float32, device=logits.device)
    kernel = _compile_bf16_softcap_lse(num_aiv, v_pad, valid_vocab, tile, use_softcap)
    if use_softcap:
        cap_f = float(softcap)
        kernel(logits, inv_temps, rmax, out_lse, rows, float(scale / cap_f), cap_f)
    else:
        kernel(logits, inv_temps, rmax, out_lse, rows, float(scale))
    return out_lse


@lru_cache(None)
def _compile_dflash_sparse_chain_accept(
    num_aiv: int,
    k_ext: int,
    k_sel: int,
    block_size: int,
    use_softcap: bool,
):
    """Single-kernel NPU sparse chain rejection sampling + residual bonus.

    Replaces ~35 small PyTorch ops in Wave 4A Path A with 1 AIV core/request,
    performing softcap + temp + per-request top_k + exact joint top_p (via
    ``FULL_LSE``) + optional min_p + early-exit chain rejection + residual
    ``(p - q)_+`` bonus sampling completely in UB.
    """
    K_PAD = 64 if k_ext <= 64 else 128
    TWO_VECS = K_PAD == 128
    pass_cfg = {"tl.enable_fast_math": True}
    BS_dyn = T.dynamic("BS")
    G_dyn = T.dynamic("G")
    TR_dyn = T.dynamic("TR")

    def _make_kernel():
        @T.prim_func
        def main_sparse_chain_accept(
            TOPK_VALS: T.Tensor((TR_dyn, k_ext), "bfloat16"),
            TOPK_IDS: T.Tensor((TR_dyn, k_ext), "int64"),
            FULL_LSE: T.Tensor((TR_dyn,), "float32"),
            CANDIDATES: T.Tensor((BS_dyn, block_size), "int64"),
            CAND_IDS: T.Tensor((BS_dyn, G_dyn, k_sel), "int64"),
            Q_ROWS: T.Tensor((BS_dyn, G_dyn, k_sel), "float32"),
            INV_TEMPS: T.Tensor((BS_dyn,), "float32"),
            TOP_KS: T.Tensor((BS_dyn,), "int32"),
            TOP_PS: T.Tensor((BS_dyn,), "float32"),
            MIN_PS: T.Tensor((BS_dyn,), "float32"),
            COINS: T.Tensor((BS_dyn, G_dyn), "float32"),
            COINS_FINAL: T.Tensor((BS_dyn,), "float32"),
            STARTS: T.Tensor((BS_dyn,), "int32"),
            VLENS: T.Tensor((BS_dyn,), "int32"),
            NUM_CORRECT: T.Tensor((BS_dyn,), "int32"),
            BONUS_OUT: T.Tensor((BS_dyn,), "int64"),
            CAP_TRIM: T.Tensor((BS_dyn,), "int32"),
            BS_s: T.int32,
            G_s: T.int32,
            TR_s: T.int32,
            compact_mode_s: T.int32,
            need_top_p_s: T.int32,
            need_min_p_s: T.int32,
            scale_div_cap_s: T.float32,
            cap_s: T.float32,
            scale_s: T.float32,
        ):
            with T.Kernel(num_aiv) as bx:
                v_ub = T.alloc_shared((K_PAD,), "bfloat16")
                prob_ub = T.alloc_shared((K_PAD,), "float32")
                res_ub = T.alloc_shared((K_PAD,), "float32")
                tid_ub = T.alloc_shared((K_PAD,), "int64")
                sc_f = T.alloc_shared((8,), "float32")
                out_corr = T.alloc_shared((8,), "int32")
                out_trim = T.alloc_shared((8,), "int32")
                out_i64 = T.alloc_shared((8,), "int64")

                if bx < BS_s:
                    num_iters = (BS_s - bx + num_aiv - 1) // num_aiv
                    for it in T.serial(num_iters):
                        b = bx + it * num_aiv
                        inv_t = INV_TEMPS[b]
                        top_k_b = T.max(
                            T.int32(1), T.min(T.int32(k_ext), TOP_KS[b])
                        )
                        top_p_b = TOP_PS[b]
                        min_p_b = MIN_PS[b]
                        start_b = STARTS[b]
                        vlen_b = T.max(
                            T.int32(1), T.min(G_s + T.int32(1), VLENS[b])
                        )
                        limit = T.if_then_else(
                            compact_mode_s != T.int32(0),
                            vlen_b - T.int32(1),
                            G_s,
                        )

                        num_corr = T.alloc_var("int32")
                        rejected = T.alloc_var("int32")
                        go = T.alloc_var("int32")
                        num_corr = T.int32(0)
                        rejected = T.int32(0)
                        go = T.int32(1)

                        # Loop over draft steps 0..limit-1 with early exit on reject.
                        for s in T.serial(G_s):
                            if (go != T.int32(0)) and (s < limit):
                                r_idx = T.max(
                                    T.int32(0),
                                    T.min(TR_s - T.int32(1), start_b + s),
                                )
                                T.copy(TOPK_VALS[r_idx, 0:k_ext], v_ub[0:k_ext])
                                full_lse_r = FULL_LSE[r_idx]
                                with T.SimdVF():
                                    m32 = S.pset(32, "PAT_ALL")
                                    one_v = S.vdup(T.float32(1.0), "float32", m32)
                                    zero_v = S.vdup(T.float32(0.0), "float32", m32)
                                    neg_inf = S.vdup(T.float32(-3.4e38), "float32", m32)
                                    if not TWO_VECS:
                                        mk = S.update_mask(top_k_b, width=32)
                                        xv = S.vcvt(
                                            S.vld(v_ub[0], "UNPK_B16"), "float32", m32
                                        )
                                        if use_softcap:
                                            u = S.vmuls(xv, scale_div_cap_s, m32)
                                            e = S.vexp(
                                                S.vmuls(
                                                    S.vabs(u, m32),
                                                    T.float32(-2.0),
                                                    m32,
                                                ),
                                                m32,
                                                precision="ftz_true",
                                            )
                                            ta = S.vdiv(
                                                S.vsub(one_v, e, m32),
                                                S.vadd(one_v, e, m32),
                                                m32,
                                                precision="ftz_true",
                                            )
                                            t = S.vsel(
                                                ta,
                                                S.vneg(ta, m32),
                                                S.vcmps(u, T.float32(0.0), m32, "ge"),
                                            )
                                            fv = S.vmuls(t, cap_s, m32)
                                        else:
                                            fv = S.vmuls(xv, scale_s, m32)
                                        sc = S.vmuls(fv, inv_t, m32)
                                        mx = S.vdupv(S.vcmax(sc, mk), m32)
                                        ex = S.vsel(
                                            S.vexp(
                                                S.vsub(sc, mx, mk),
                                                mk,
                                                precision="ftz_true",
                                            ),
                                            zero_v,
                                            mk,
                                        )
                                        sum_ex = S.vdupv(S.vcadd(ex, mk), m32)
                                        pr = S.vsel(
                                            S.vdiv(ex, sum_ex, mk, precision="ftz_true"),
                                            zero_v,
                                            mk,
                                        )
                                        S.vsts(prob_ub[0], pr, m32, "NORM_B32")
                                        tk_lse = S.vadd(
                                            mx,
                                            S.vln(
                                                S.vmaxs(sum_ex, T.float32(1e-38), m32),
                                                m32,
                                                precision="ftz_true",
                                            ),
                                            m32,
                                        )
                                        tk_mass = S.vmaxs(
                                            S.vexp(
                                                S.vsub(
                                                    tk_lse,
                                                    S.vdup(full_lse_r, "float32", m32),
                                                    m32,
                                                ),
                                                m32,
                                                precision="ftz_true",
                                            ),
                                            T.float32(1e-30),
                                            m32,
                                        )
                                        adj_p = S.vmin(
                                            S.vdiv(
                                                S.vdup(top_p_b, "float32", m32),
                                                tk_mass,
                                                m32,
                                                precision="ftz_true",
                                            ),
                                            one_v,
                                            m32,
                                        )
                                        S.vsts(sc_f[0], adj_p, m32, "ONEPT_B32")
                                    else:
                                        k_lo = T.min(top_k_b, T.int32(64))
                                        k_hi = T.max(
                                            T.int32(0), top_k_b - T.int32(64)
                                        )
                                        m_lo = S.update_mask(k_lo, width=32)
                                        m_hi = S.update_mask(k_hi, width=32)
                                        x0 = S.vcvt(
                                            S.vld(v_ub[0], "UNPK_B16"), "float32", m32
                                        )
                                        x1 = S.vcvt(
                                            S.vld(v_ub[64], "UNPK_B16"), "float32", m32
                                        )
                                        if use_softcap:
                                            u0 = S.vmuls(x0, scale_div_cap_s, m32)
                                            e0 = S.vexp(
                                                S.vmuls(
                                                    S.vabs(u0, m32),
                                                    T.float32(-2.0),
                                                    m32,
                                                ),
                                                m32,
                                                precision="ftz_true",
                                            )
                                            ta0 = S.vdiv(
                                                S.vsub(one_v, e0, m32),
                                                S.vadd(one_v, e0, m32),
                                                m32,
                                                precision="ftz_true",
                                            )
                                            f0 = S.vmuls(
                                                S.vsel(
                                                    ta0,
                                                    S.vneg(ta0, m32),
                                                    S.vcmps(
                                                        u0, T.float32(0.0), m32, "ge"
                                                    ),
                                                ),
                                                cap_s,
                                                m32,
                                            )
                                            u1 = S.vmuls(x1, scale_div_cap_s, m32)
                                            e1 = S.vexp(
                                                S.vmuls(
                                                    S.vabs(u1, m32),
                                                    T.float32(-2.0),
                                                    m32,
                                                ),
                                                m32,
                                                precision="ftz_true",
                                            )
                                            ta1 = S.vdiv(
                                                S.vsub(one_v, e1, m32),
                                                S.vadd(one_v, e1, m32),
                                                m32,
                                                precision="ftz_true",
                                            )
                                            f1 = S.vmuls(
                                                S.vsel(
                                                    ta1,
                                                    S.vneg(ta1, m32),
                                                    S.vcmps(
                                                        u1, T.float32(0.0), m32, "ge"
                                                    ),
                                                ),
                                                cap_s,
                                                m32,
                                            )
                                        else:
                                            f0 = S.vmuls(x0, scale_s, m32)
                                            f1 = S.vmuls(x1, scale_s, m32)
                                        sc0 = S.vsel(
                                            S.vmuls(f0, inv_t, m32), neg_inf, m_lo
                                        )
                                        sc1 = S.vsel(
                                            S.vmuls(f1, inv_t, m32), neg_inf, m_hi
                                        )
                                        mx = S.vdupv(
                                            S.vcmax(S.vmax(sc0, sc1, m32), m32), m32
                                        )
                                        ex0 = S.vsel(
                                            S.vexp(
                                                S.vsub(sc0, mx, m_lo),
                                                m_lo,
                                                precision="ftz_true",
                                            ),
                                            zero_v,
                                            m_lo,
                                        )
                                        ex1 = S.vsel(
                                            S.vexp(
                                                S.vsub(sc1, mx, m_hi),
                                                m_hi,
                                                precision="ftz_true",
                                            ),
                                            zero_v,
                                            m_hi,
                                        )
                                        sum_ex = S.vdupv(
                                            S.vcadd(S.vadd(ex0, ex1, m32), m32), m32
                                        )
                                        pr0 = S.vsel(
                                            S.vdiv(
                                                ex0, sum_ex, m_lo, precision="ftz_true"
                                            ),
                                            zero_v,
                                            m_lo,
                                        )
                                        pr1 = S.vsel(
                                            S.vdiv(
                                                ex1, sum_ex, m_hi, precision="ftz_true"
                                            ),
                                            zero_v,
                                            m_hi,
                                        )
                                        S.vsts(prob_ub[0], pr0, m32, "NORM_B32")
                                        S.vsts(prob_ub[64], pr1, m32, "NORM_B32")
                                        tk_lse = S.vadd(
                                            mx,
                                            S.vln(
                                                S.vmaxs(sum_ex, T.float32(1e-38), m32),
                                                m32,
                                                precision="ftz_true",
                                            ),
                                            m32,
                                        )
                                        tk_mass = S.vmaxs(
                                            S.vexp(
                                                S.vsub(
                                                    tk_lse,
                                                    S.vdup(full_lse_r, "float32", m32),
                                                    m32,
                                                ),
                                                m32,
                                                precision="ftz_true",
                                            ),
                                            T.float32(1e-30),
                                            m32,
                                        )
                                        adj_p = S.vmin(
                                            S.vdiv(
                                                S.vdup(top_p_b, "float32", m32),
                                                tk_mass,
                                                m32,
                                                precision="ftz_true",
                                            ),
                                            one_v,
                                            m32,
                                        )
                                        S.vsts(sc_f[0], adj_p, m32, "ONEPT_B32")

                                if need_top_p_s != T.int32(0):
                                    adj_p_s = sc_f[0]
                                    csum = T.alloc_var("float32")
                                    ksum = T.alloc_var("float32")
                                    csum = T.float32(0.0)
                                    ksum = T.float32(0.0)
                                    for j in T.serial(top_k_b):
                                        pj = prob_ub[j]
                                        if csum > adj_p_s:
                                            prob_ub[j] = T.float32(0.0)
                                        else:
                                            ksum = ksum + pj
                                        csum = csum + pj
                                    inv_ks = T.float32(1.0) / T.max(
                                        ksum, T.float32(1e-30)
                                    )
                                    for j in T.serial(top_k_b):
                                        prob_ub[j] = prob_ub[j] * inv_ks

                                if (need_min_p_s != T.int32(0)) and (
                                    min_p_b > T.float32(0.0)
                                ):
                                    max_p = T.alloc_var("float32")
                                    max_p = T.float32(0.0)
                                    for j in T.serial(top_k_b):
                                        max_p = T.max(max_p, prob_ub[j])
                                    thresh = min_p_b * max_p
                                    msum = T.alloc_var("float32")
                                    msum = T.float32(0.0)
                                    for j in T.serial(top_k_b):
                                        pj = prob_ub[j]
                                        if pj < thresh:
                                            prob_ub[j] = T.float32(0.0)
                                        else:
                                            msum = msum + pj
                                    inv_ms = T.float32(1.0) / T.max(
                                        msum, T.float32(1e-30)
                                    )
                                    for j in T.serial(top_k_b):
                                        prob_ub[j] = prob_ub[j] * inv_ms

                                dt = CANDIDATES[b, s + T.int32(1)]
                                p_d = T.alloc_var("float32")
                                q_d = T.alloc_var("float32")
                                p_d = T.float32(0.0)
                                q_d = T.float32(0.0)
                                for j in T.serial(top_k_b):
                                    tid_j = TOPK_IDS[r_idx, j]
                                    tid_ub[j] = tid_j
                                    if tid_j == dt:
                                        p_d = p_d + prob_ub[j]
                                for c in T.serial(k_sel):
                                    cid_c = CAND_IDS[b, s, c]
                                    qv_c = Q_ROWS[b, s, c]
                                    if cid_c == dt:
                                        q_d = q_d + qv_c
                                coin_s = COINS[b, s]
                                if (
                                    (q_d > T.float32(0.0))
                                    and (q_d <= T.float32(1.0))
                                    and (coin_s * q_d < p_d)
                                ):
                                    num_corr = num_corr + T.int32(1)
                                else:
                                    rejected = T.int32(1)
                                    go = T.int32(0)

                        # Cap trim check (only active in static cap_accept mode).
                        cap_trim = T.alloc_var("int32")
                        bonus_tok = T.alloc_var("int64")
                        cap_trim = T.int32(0)
                        bonus_tok = T.int64(0)
                        max_corr = vlen_b - T.int32(1)
                        if (compact_mode_s == T.int32(0)) and (num_corr > max_corr):
                            cap_trim = num_corr - max_corr
                            num_corr = max_corr
                            bonus_tok = CANDIDATES[b, num_corr + T.int32(1)]
                        else:
                            if rejected == T.int32(0):
                                # All verified drafts accepted: compute probs for bonus slot num_corr.
                                r_fin = T.max(
                                    T.int32(0),
                                    T.min(TR_s - T.int32(1), start_b + num_corr),
                                )
                                T.copy(TOPK_VALS[r_fin, 0:k_ext], v_ub[0:k_ext])
                                full_lse_f = FULL_LSE[r_fin]
                                with T.SimdVF():
                                    m32 = S.pset(32, "PAT_ALL")
                                    one_v = S.vdup(T.float32(1.0), "float32", m32)
                                    zero_v = S.vdup(T.float32(0.0), "float32", m32)
                                    neg_inf = S.vdup(
                                        T.float32(-3.4e38), "float32", m32
                                    )
                                    if not TWO_VECS:
                                        mk = S.update_mask(top_k_b, width=32)
                                        xv = S.vcvt(
                                            S.vld(v_ub[0], "UNPK_B16"), "float32", m32
                                        )
                                        if use_softcap:
                                            u = S.vmuls(xv, scale_div_cap_s, m32)
                                            e = S.vexp(
                                                S.vmuls(
                                                    S.vabs(u, m32),
                                                    T.float32(-2.0),
                                                    m32,
                                                ),
                                                m32,
                                                precision="ftz_true",
                                            )
                                            ta = S.vdiv(
                                                S.vsub(one_v, e, m32),
                                                S.vadd(one_v, e, m32),
                                                m32,
                                                precision="ftz_true",
                                            )
                                            t = S.vsel(
                                                ta,
                                                S.vneg(ta, m32),
                                                S.vcmps(u, T.float32(0.0), m32, "ge"),
                                            )
                                            fv = S.vmuls(t, cap_s, m32)
                                        else:
                                            fv = S.vmuls(xv, scale_s, m32)
                                        sc = S.vmuls(fv, inv_t, m32)
                                        mx = S.vdupv(S.vcmax(sc, mk), m32)
                                        ex = S.vsel(
                                            S.vexp(
                                                S.vsub(sc, mx, mk),
                                                mk,
                                                precision="ftz_true",
                                            ),
                                            zero_v,
                                            mk,
                                        )
                                        sum_ex = S.vdupv(S.vcadd(ex, mk), m32)
                                        pr = S.vsel(
                                            S.vdiv(
                                                ex, sum_ex, mk, precision="ftz_true"
                                            ),
                                            zero_v,
                                            mk,
                                        )
                                        S.vsts(prob_ub[0], pr, m32, "NORM_B32")
                                        tk_lse = S.vadd(
                                            mx,
                                            S.vln(
                                                S.vmaxs(sum_ex, T.float32(1e-38), m32),
                                                m32,
                                                precision="ftz_true",
                                            ),
                                            m32,
                                        )
                                        tk_mass = S.vmaxs(
                                            S.vexp(
                                                S.vsub(
                                                    tk_lse,
                                                    S.vdup(full_lse_f, "float32", m32),
                                                    m32,
                                                ),
                                                m32,
                                                precision="ftz_true",
                                            ),
                                            T.float32(1e-30),
                                            m32,
                                        )
                                        adj_p = S.vmin(
                                            S.vdiv(
                                                S.vdup(top_p_b, "float32", m32),
                                                tk_mass,
                                                m32,
                                                precision="ftz_true",
                                            ),
                                            one_v,
                                            m32,
                                        )
                                        S.vsts(sc_f[0], adj_p, m32, "ONEPT_B32")
                                    else:
                                        k_lo = T.min(top_k_b, T.int32(64))
                                        k_hi = T.max(
                                            T.int32(0), top_k_b - T.int32(64)
                                        )
                                        m_lo = S.update_mask(k_lo, width=32)
                                        m_hi = S.update_mask(k_hi, width=32)
                                        x0 = S.vcvt(
                                            S.vld(v_ub[0], "UNPK_B16"), "float32", m32
                                        )
                                        x1 = S.vcvt(
                                            S.vld(v_ub[64], "UNPK_B16"), "float32", m32
                                        )
                                        if use_softcap:
                                            u0 = S.vmuls(x0, scale_div_cap_s, m32)
                                            e0 = S.vexp(
                                                S.vmuls(
                                                    S.vabs(u0, m32),
                                                    T.float32(-2.0),
                                                    m32,
                                                ),
                                                m32,
                                                precision="ftz_true",
                                            )
                                            ta0 = S.vdiv(
                                                S.vsub(one_v, e0, m32),
                                                S.vadd(one_v, e0, m32),
                                                m32,
                                                precision="ftz_true",
                                            )
                                            f0 = S.vmuls(
                                                S.vsel(
                                                    ta0,
                                                    S.vneg(ta0, m32),
                                                    S.vcmps(
                                                        u0, T.float32(0.0), m32, "ge"
                                                    ),
                                                ),
                                                cap_s,
                                                m32,
                                            )
                                            u1 = S.vmuls(x1, scale_div_cap_s, m32)
                                            e1 = S.vexp(
                                                S.vmuls(
                                                    S.vabs(u1, m32),
                                                    T.float32(-2.0),
                                                    m32,
                                                ),
                                                m32,
                                                precision="ftz_true",
                                            )
                                            ta1 = S.vdiv(
                                                S.vsub(one_v, e1, m32),
                                                S.vadd(one_v, e1, m32),
                                                m32,
                                                precision="ftz_true",
                                            )
                                            f1 = S.vmuls(
                                                S.vsel(
                                                    ta1,
                                                    S.vneg(ta1, m32),
                                                    S.vcmps(
                                                        u1, T.float32(0.0), m32, "ge"
                                                    ),
                                                ),
                                                cap_s,
                                                m32,
                                            )
                                        else:
                                            f0 = S.vmuls(x0, scale_s, m32)
                                            f1 = S.vmuls(x1, scale_s, m32)
                                        sc0 = S.vsel(
                                            S.vmuls(f0, inv_t, m32), neg_inf, m_lo
                                        )
                                        sc1 = S.vsel(
                                            S.vmuls(f1, inv_t, m32), neg_inf, m_hi
                                        )
                                        mx = S.vdupv(
                                            S.vcmax(S.vmax(sc0, sc1, m32), m32), m32
                                        )
                                        ex0 = S.vsel(
                                            S.vexp(
                                                S.vsub(sc0, mx, m_lo),
                                                m_lo,
                                                precision="ftz_true",
                                            ),
                                            zero_v,
                                            m_lo,
                                        )
                                        ex1 = S.vsel(
                                            S.vexp(
                                                S.vsub(sc1, mx, m_hi),
                                                m_hi,
                                                precision="ftz_true",
                                            ),
                                            zero_v,
                                            m_hi,
                                        )
                                        sum_ex = S.vdupv(
                                            S.vcadd(S.vadd(ex0, ex1, m32), m32), m32
                                        )
                                        pr0 = S.vsel(
                                            S.vdiv(
                                                ex0, sum_ex, m_lo, precision="ftz_true"
                                            ),
                                            zero_v,
                                            m_lo,
                                        )
                                        pr1 = S.vsel(
                                            S.vdiv(
                                                ex1, sum_ex, m_hi, precision="ftz_true"
                                            ),
                                            zero_v,
                                            m_hi,
                                        )
                                        S.vsts(prob_ub[0], pr0, m32, "NORM_B32")
                                        S.vsts(prob_ub[64], pr1, m32, "NORM_B32")
                                        tk_lse = S.vadd(
                                            mx,
                                            S.vln(
                                                S.vmaxs(sum_ex, T.float32(1e-38), m32),
                                                m32,
                                                precision="ftz_true",
                                            ),
                                            m32,
                                        )
                                        tk_mass = S.vmaxs(
                                            S.vexp(
                                                S.vsub(
                                                    tk_lse,
                                                    S.vdup(full_lse_f, "float32", m32),
                                                    m32,
                                                ),
                                                m32,
                                                precision="ftz_true",
                                            ),
                                            T.float32(1e-30),
                                            m32,
                                        )
                                        adj_p = S.vmin(
                                            S.vdiv(
                                                S.vdup(top_p_b, "float32", m32),
                                                tk_mass,
                                                m32,
                                                precision="ftz_true",
                                            ),
                                            one_v,
                                            m32,
                                        )
                                        S.vsts(sc_f[0], adj_p, m32, "ONEPT_B32")

                                if need_top_p_s != T.int32(0):
                                    adj_p_f = sc_f[0]
                                    csum = T.alloc_var("float32")
                                    ksum = T.alloc_var("float32")
                                    csum = T.float32(0.0)
                                    ksum = T.float32(0.0)
                                    for j in T.serial(top_k_b):
                                        pj = prob_ub[j]
                                        if csum > adj_p_f:
                                            prob_ub[j] = T.float32(0.0)
                                        else:
                                            ksum = ksum + pj
                                        csum = csum + pj
                                    inv_ks = T.float32(1.0) / T.max(
                                        ksum, T.float32(1e-30)
                                    )
                                    for j in T.serial(top_k_b):
                                        prob_ub[j] = prob_ub[j] * inv_ks

                                if (need_min_p_s != T.int32(0)) and (
                                    min_p_b > T.float32(0.0)
                                ):
                                    max_p = T.alloc_var("float32")
                                    max_p = T.float32(0.0)
                                    for j in T.serial(top_k_b):
                                        max_p = T.max(max_p, prob_ub[j])
                                    thresh = min_p_b * max_p
                                    msum = T.alloc_var("float32")
                                    msum = T.float32(0.0)
                                    for j in T.serial(top_k_b):
                                        pj = prob_ub[j]
                                        if pj < thresh:
                                            prob_ub[j] = T.float32(0.0)
                                        else:
                                            msum = msum + pj
                                    inv_ms = T.float32(1.0) / T.max(
                                        msum, T.float32(1e-30)
                                    )
                                    for j in T.serial(top_k_b):
                                        prob_ub[j] = prob_ub[j] * inv_ms

                                for j in T.serial(top_k_b):
                                    tid_ub[j] = TOPK_IDS[r_fin, j]
                                    res_ub[j] = prob_ub[j]
                            else:
                                # Rejected at slot num_corr: prob_ub & tid_ub already hold slot num_corr!
                                rsum = T.alloc_var("float32")
                                rsum = T.float32(0.0)
                                for j in T.serial(top_k_b):
                                    tid_j = tid_ub[j]
                                    q_sup = T.alloc_var("float32")
                                    q_sup = T.float32(0.0)
                                    for c in T.serial(k_sel):
                                        if CAND_IDS[b, num_corr, c] == tid_j:
                                            q_sup = q_sup + Q_ROWS[b, num_corr, c]
                                    if (q_sup < T.float32(0.0)) or (
                                        q_sup > T.float32(1.0)
                                    ):
                                        q_sup = T.float32(0.0)
                                    rv = T.max(prob_ub[j] - q_sup, T.float32(0.0))
                                    res_ub[j] = rv
                                    rsum = rsum + rv
                                if rsum <= T.float32(0.0):
                                    for j in T.serial(top_k_b):
                                        res_ub[j] = prob_ub[j]

                            norm_sum = T.alloc_var("float32")
                            norm_sum = T.float32(0.0)
                            for j in T.serial(top_k_b):
                                norm_sum = norm_sum + res_ub[j]
                            target_u = COINS_FINAL[b] * norm_sum
                            cdf = T.alloc_var("float32")
                            picked = T.alloc_var("int32")
                            chosen_j = T.alloc_var("int32")
                            last_pos = T.alloc_var("int32")
                            cdf = T.float32(0.0)
                            picked = T.int32(0)
                            chosen_j = T.int32(0)
                            last_pos = T.int32(0)
                            for j in T.serial(top_k_b):
                                rv = res_ub[j]
                                if rv > T.float32(0.0):
                                    last_pos = j
                                cdf = cdf + rv
                                if (picked == T.int32(0)) and (cdf > target_u):
                                    chosen_j = j
                                    picked = T.int32(1)
                            if picked == T.int32(0):
                                chosen_j = last_pos
                            bonus_tok = tid_ub[chosen_j]

                        out_corr[0] = num_corr
                        out_trim[0] = cap_trim
                        out_i64[0] = bonus_tok
                        T.copy(out_corr[0:1], NUM_CORRECT[b : b + 1])
                        T.copy(out_trim[0:1], CAP_TRIM[b : b + 1])
                        T.copy(out_i64[0:1], BONUS_OUT[b : b + 1])

        return main_sparse_chain_accept

    return _compile_tl(_make_kernel(), pass_cfg)


def fused_dflash_sparse_chain_accept(
    *,
    topk_vals: torch.Tensor,
    topk_ids: torch.Tensor,
    full_lse: Optional[torch.Tensor],
    candidates: torch.Tensor,
    candidate_ids: torch.Tensor,
    q_rows: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    min_ps: torch.Tensor,
    coins: torch.Tensor,
    coins_final: torch.Tensor,
    starts: torch.Tensor,
    vlens: torch.Tensor,
    compact_mode: bool,
    need_top_p: bool,
    need_min_p: bool,
    logit_scale: Optional[float] = None,
    softcap: Optional[float] = None,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Single-launch fused sparse chain rejection sampling + residual bonus on NPU."""
    if not is_tilelang_ascend_available():
        return None
    if (
        topk_vals.ndim != 2
        or topk_ids.ndim != 2
        or topk_vals.shape != topk_ids.shape
        or topk_vals.dtype != torch.bfloat16
        or topk_ids.dtype != torch.int64
        or not topk_vals.is_contiguous()
        or not topk_ids.is_contiguous()
    ):
        return None
    t_real, k_ext = topk_vals.shape
    if t_real == 0 or not (1 <= k_ext <= 128):
        return None
    bs, block_size = candidates.shape
    _, active_gamma, k_sel = candidate_ids.shape
    if bs == 0 or active_gamma <= 0 or active_gamma >= block_size or k_sel <= 0:
        return None
    scale = 1.0 if logit_scale is None else float(logit_scale)
    if scale <= 0.0:
        return None
    use_softcap = softcap is not None and float(softcap) > 0.0
    device = topk_vals.device
    if full_lse is None:
        full_lse = torch.zeros((t_real,), dtype=torch.float32, device=device)
    else:
        full_lse = full_lse.reshape(t_real).to(device=device, dtype=torch.float32).contiguous()

    cands_i64 = candidates.to(device=device, dtype=torch.int64).contiguous()
    cids_i64 = candidate_ids.to(device=device, dtype=torch.int64).contiguous()
    q_f32 = q_rows.to(device=device, dtype=torch.float32).contiguous()
    inv_temps_f32 = (
        1.0
        / temperatures.reshape(bs)
        .to(device=device, dtype=torch.float32)
        .clamp_min(1e-5)
    ).contiguous()
    tks_i32 = top_ks.reshape(bs).to(device=device, dtype=torch.int32).contiguous()
    tps_f32 = top_ps.reshape(bs).to(device=device, dtype=torch.float32).contiguous()
    mps_f32 = min_ps.reshape(bs).to(device=device, dtype=torch.float32).contiguous()
    coins_f32 = coins[:, :active_gamma].to(device=device, dtype=torch.float32).contiguous()
    coins_fin_f32 = coins_final.reshape(bs).to(device=device, dtype=torch.float32).contiguous()
    starts_i32 = starts.reshape(bs).to(device=device, dtype=torch.int32).contiguous()
    vlens_i32 = vlens.reshape(bs).to(device=device, dtype=torch.int32).contiguous()

    num_correct = torch.empty((bs,), dtype=torch.int32, device=device)
    bonus_out = torch.empty((bs,), dtype=torch.int64, device=device)
    cap_trim = torch.empty((bs,), dtype=torch.int32, device=device)

    num_aiv = _get_num_aiv(topk_vals)
    kernel = _compile_dflash_sparse_chain_accept(
        num_aiv, k_ext, k_sel, block_size, use_softcap
    )
    cap_f = float(softcap) if use_softcap else 1.0
    scale_div_cap = float(scale / cap_f) if use_softcap else 0.0
    kernel(
        topk_vals,
        topk_ids,
        full_lse,
        cands_i64,
        cids_i64,
        q_f32,
        inv_temps_f32,
        tks_i32,
        tps_f32,
        mps_f32,
        coins_f32,
        coins_fin_f32,
        starts_i32,
        vlens_i32,
        num_correct,
        bonus_out,
        cap_trim,
        int(bs),
        int(active_gamma),
        int(t_real),
        1 if compact_mode else 0,
        1 if need_top_p else 0,
        1 if need_min_p else 0,
        scale_div_cap,
        cap_f,
        float(scale),
    )
    return num_correct, bonus_out, cap_trim
