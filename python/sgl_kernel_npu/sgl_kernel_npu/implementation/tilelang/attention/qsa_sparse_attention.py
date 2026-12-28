"""TileLang-Ascend general sparse GQA over physical slots (Ascend 950 / arch35, zero BiShengIR).

Architecture:
- Pre-scan (AIV SimdVF): reverse-scans 8x64-slot chunks for early exit on causal
  prefill, then classifies each active 64-slot tile as contiguous (base slot >= 0),
  empty (-2), or sparse/partial (-1) using 64-wide SIMD reductions.
- Attention core (MixedKernel Cube + Vector):
  - Direct GM->L1 Q load (zero UB round-trip).
  - Supports arbitrary (Hq, Hkv) GQA ratios (partitioning group > 16 into uniform
    sub-groups <= 16), 64-aligned head dimensions up to 256, and arbitrary slot widths.
  - Loop 1 (leading contiguous 64-slot tiles): 2-stage software-pipelined Cube QK
    and Cube PV with direct L0C->UB and UB->L1 paths and single-pass SimdVF softmax.
  - Loop 2 (sparse 4-slot QSA bursts, non-leading contiguous, or partial tail):
    unified Cube QK + Cube PV (via L1->L0B transpose) path; non-leading contiguous
    tiles load K/V directly GM->L1, while full-valid 4-slot sparse tiles skip UB
    zeroing (zeroing V UB only when invalid/tail slots exist for exact anomaly
    isolation).
- Split-K merge (AIV SimdVF): wave-balanced dynamic-SPLITS (<= 16 splits) merge.
"""

from functools import lru_cache

import tilelang
import tilelang.ascend.language as T
import torch
from tilelang.ascend.language import simd as S

from ...utils.device_utils import get_npu_core_counts

_MAX_SPLITS = 16
_VL = 64
# Ascend 950 L0B capacity is 64 KB; k_l0b[64, D] + v_l0b[D, 64] in BF16 needs 256*D bytes -> D <= 256.
_MAX_TILELANG_DIM = 256
_MAX_CUBE_GROUP = 16


def _choose_sub_group(group: int) -> int | None:
    if group <= 0:
        return None
    if group <= _MAX_CUBE_GROUP:
        return group
    for d in range(_MAX_CUBE_GROUP, 1, -1):
        if group % d == 0:
            return d
    return None


def can_run_sparse_attention(q, k, v, slots) -> bool:
    """Validate general TileLang sparse-attention metadata without device reads."""
    if not (
        q.device.type == "npu"
        and q.ndim == k.ndim == v.ndim == 3
        and slots.ndim == 2
        and q.dtype == k.dtype == v.dtype == torch.bfloat16
        and q.device == k.device == v.device == slots.device
        and k.shape == v.shape
        and q.shape[0] == slots.shape[0]
        and slots.dtype == torch.int32
    ):
        return False
    heads, kv_heads = q.shape[1], k.shape[1]
    dim = q.shape[2]
    if (
        heads <= 0
        or kv_heads <= 0
        or heads % kv_heads != 0
        or _choose_sub_group(heads // kv_heads) is None
    ):
        return False
    if dim != k.shape[2] or dim < _VL or dim > _MAX_TILELANG_DIM or dim % _VL != 0:
        return False
    if (
        k.shape[0] > 2**31 - 1
        or slots.shape[1] > 2**31 - 1
        or q.numel() > 2**31 - 1
        or k.numel() > 2**31 - 1
        or v.numel() > 2**31 - 1
        or slots.numel() > 2**31 - 1
    ):
        return False
    return (
        k.stride() == v.stride() == (kv_heads * dim, dim, 1)
        and q.stride(2) == 1
        and q.stride(1) >= dim
        and q.stride(0) >= (heads - 1) * q.stride(1) + dim
        and slots.stride(1) == 1
        and slots.stride(0) >= slots.shape[1]
    )


@lru_cache(None)
def _compile_scan(num_blocks: int):
    BLOCK = 64
    CHUNK_TILES = 8
    CHUNK_ELEMS = CHUNK_TILES * BLOCK  # 512 int32 = 2 KB burst DMA

    @T.prim_func
    def main(
        Slots: T.Tensor((T.dynamic("R"), T.dynamic("W")), "int32"),
        ActiveTiles: T.Tensor((T.dynamic("R"),), "int32"),
        ContigTiles: T.Tensor((T.dynamic("R"),), "int32"),
        TileBase: T.Tensor((T.dynamic("R"), T.dynamic("NT")), "int32"),
        R_s: T.int32,
        W_s: T.int32,
        NT_s: T.int32,
    ):
        with T.Kernel(num_blocks) as bx:
            chk_ub = T.alloc_shared((CHUNK_ELEMS,), "int32")
            sl_ub = T.alloc_shared((BLOCK,), "int32")
            max_ub = T.alloc_shared((64,), "int32")
            mind_ub = T.alloc_shared((64,), "int32")
            maxd_ub = T.alloc_shared((64,), "int32")
            tb_ub = T.alloc_shared((CHUNK_TILES,), "int32")
            iters = (R_s + num_blocks - 1) // num_blocks
            for it in T.serial(iters):
                row = bx + it * num_blocks
                if row < R_s:
                    full_tiles = W_s // BLOCK
                    full_chunks = full_tiles // CHUNK_TILES
                    rem_full = full_tiles - full_chunks * CHUNK_TILES
                    last_t = T.alloc_var("int32", init=0)

                    # 1. Check final partial tile (<64 slots) first.
                    if full_tiles < NT_s:
                        c0 = full_tiles * BLOCK
                        rem = W_s - c0
                        has_valid = T.alloc_var("int32", init=0)
                        for k in T.serial(rem):
                            if Slots[row, c0 + k] >= 0:
                                has_valid = 1
                        if has_valid == 1:
                            last_t = full_tiles + 1
                            TileBase[row, full_tiles] = -1

                    # 2. Reverse-scan remainder full tiles above full_chunks*8.
                    if last_t == 0 and rem_full > 0:
                        tr = T.alloc_var("int32", init=full_tiles - 1)
                        t_lo = full_chunks * CHUNK_TILES
                        while tr >= t_lo and last_t == 0:
                            c0 = tr * BLOCK
                            T.copy(Slots[row, c0 : c0 + BLOCK], sl_ub)
                            with T.SimdVF():
                                m32 = S.pset(32, "PAT_ALL")
                                m1 = S.pset(32, "PAT_VL1")
                                S.vsts(
                                    max_ub[0],
                                    S.vcmax(S.vld(sl_ub[0], "NORM"), m32),
                                    m1,
                                    "ONEPT_B32",
                                )
                            if max_ub[0] >= 0:
                                last_t = tr + 1
                            tr = tr - 1

                    # 3. Reverse-scan 512-slot chunks (8 tiles per DMA!).
                    if last_t == 0 and full_chunks > 0:
                        ck = T.alloc_var("int32", init=full_chunks - 1)
                        while ck >= 0 and last_t == 0:
                            c0 = ck * CHUNK_ELEMS
                            T.copy(
                                Slots[row, c0 : c0 + CHUNK_ELEMS],
                                chk_ub,
                            )
                            with T.SimdVF():
                                m32 = S.pset(32, "PAT_ALL")
                                m1 = S.pset(32, "PAT_VL1")
                                for j in range(CHUNK_TILES):
                                    S.vsts(
                                        max_ub[j],
                                        S.vcmax(S.vld(chk_ub[j * BLOCK], "NORM"), m32),
                                        m1,
                                        "ONEPT_B32",
                                    )
                            for j_rev in T.serial(CHUNK_TILES):
                                j = CHUNK_TILES - 1 - j_rev
                                if last_t == 0 and max_ub[j] >= 0:
                                    last_t = ck * CHUNK_TILES + j + 1
                            ck = ck - 1

                    # 4. Forward-classify ONLY active full tiles [0, scan_end).
                    scan_end = T.min(last_t, full_tiles)
                    scan_chunks = scan_end // CHUNK_TILES
                    lead_c = T.alloc_var("int32", init=0)
                    lead_ok = T.alloc_var("int32", init=1)

                    for ck in T.serial(scan_chunks):
                        c0 = ck * CHUNK_ELEMS
                        T.copy(Slots[row, c0 : c0 + CHUNK_ELEMS], chk_ub)
                        with T.SimdVF():
                            m32 = S.pset(32, "PAT_ALL")
                            m1 = S.pset(32, "PAT_VL1")
                            ramp = S.vci(T.int32(0), "int32")
                            for j in range(CHUNK_TILES):
                                sv = S.vld(chk_ub[j * BLOCK], "NORM")
                                diff = S.vsub(sv, ramp, m32)
                                S.vsts(max_ub[j], S.vcmax(sv, m32), m1, "ONEPT_B32")
                                S.vsts(mind_ub[j], S.vcmin(diff, m32), m1, "ONEPT_B32")
                                S.vsts(maxd_ub[j], S.vcmax(diff, m32), m1, "ONEPT_B32")
                        for j in T.serial(CHUNK_TILES):
                            t = ck * CHUNK_TILES + j
                            ms = max_ub[j]
                            md0 = mind_ub[j]
                            md1 = maxd_ub[j]
                            if ms < 0:
                                tb_ub[j] = -2
                                lead_ok = 0
                            elif md0 >= 0 and md0 == md1:
                                tb_ub[j] = md0
                                if lead_ok == 1:
                                    lead_c = t + 1
                            else:
                                tb_ub[j] = -1
                                lead_ok = 0
                        T.copy(
                            tb_ub,
                            TileBase[row, ck * CHUNK_TILES : (ck + 1) * CHUNK_TILES],
                        )

                    for t in T.serial(scan_chunks * CHUNK_TILES, scan_end):
                        c0 = t * BLOCK
                        T.copy(Slots[row, c0 : c0 + BLOCK], sl_ub)
                        with T.SimdVF():
                            m32 = S.pset(32, "PAT_ALL")
                            m1 = S.pset(32, "PAT_VL1")
                            sv = S.vld(sl_ub[0], "NORM")
                            ramp = S.vci(T.int32(0), "int32")
                            diff = S.vsub(sv, ramp, m32)
                            S.vsts(max_ub[0], S.vcmax(sv, m32), m1, "ONEPT_B32")
                            S.vsts(mind_ub[0], S.vcmin(diff, m32), m1, "ONEPT_B32")
                            S.vsts(maxd_ub[0], S.vcmax(diff, m32), m1, "ONEPT_B32")
                        ms = max_ub[0]
                        md0 = mind_ub[0]
                        md1 = maxd_ub[0]
                        if ms < 0:
                            TileBase[row, t] = -2
                            lead_ok = 0
                        elif md0 >= 0 and md0 == md1:
                            TileBase[row, t] = md0
                            if lead_ok == 1:
                                lead_c = t + 1
                        else:
                            TileBase[row, t] = -1
                            lead_ok = 0

                    ActiveTiles[row] = last_t
                    ContigTiles[row] = lead_c

    return tilelang.compile(main, target="ascend")


@lru_cache(None)
def _compile_qsa_cube(
    sub_group: int, q_splits: int, hkv: int, dim: int, use_split: bool, num_blocks: int
):
    BR = 16
    ROWS = 16
    BC = 64
    D = dim
    VL = _VL
    GROUP = sub_group
    Q_SPLITS = q_splits
    HKV = hkv
    TOTAL_HEADS = GROUP * Q_SPLITS * HKV

    @T.prim_func
    def main(
        Q: T.Tensor((T.dynamic("R"), TOTAL_HEADS, D), "bfloat16"),
        K: T.Tensor((T.dynamic("N"), HKV, D), "bfloat16"),
        V: T.Tensor((T.dynamic("N"), HKV, D), "bfloat16"),
        Slots: T.Tensor((T.dynamic("R"), T.dynamic("W")), "int32"),
        ActiveTiles: T.Tensor((T.dynamic("R"),), "int32"),
        ContigTiles: T.Tensor((T.dynamic("R"),), "int32"),
        TileBase: T.Tensor((T.dynamic("R"), T.dynamic("NT")), "int32"),
        Out: T.Tensor((T.dynamic("R"), TOTAL_HEADS, D), "bfloat16"),
        Partial: T.Tensor((T.dynamic("UP"), D), "float32"),
        Maxima: T.Tensor((T.dynamic("UP"),), "float32"),
        Sums: T.Tensor((T.dynamic("UP"),), "float32"),
        R_s: T.int32,
        W_s: T.int32,
        SPLITS_s: T.int32,
        TILES_PER_SPLIT: T.int32,
        scale_s: T.float32,
    ):
        with T.MixedKernel(num_blocks, sids=1) as (bx, sid):
            q_l1 = T.alloc_l1((BR, D), "bfloat16")
            k_l1 = T.alloc_l1((BC, D), "bfloat16")
            v_l1 = T.alloc_l1((D, BC), "bfloat16")
            k_sp_l1 = T.alloc_l1((BC, D), "bfloat16")
            v_sp_l1 = T.alloc_l1((BC, D), "bfloat16")
            p_l1 = T.alloc_l1((BR, BC), "bfloat16")

            q_l0a = T.alloc_l0a((BR, D), "bfloat16")
            k_l0b = T.alloc_l0b((BC, D), "bfloat16")
            p_l0a = T.alloc_l0a((BR, BC), "bfloat16")
            v_l0b = T.alloc_l0b((D, BC), "bfloat16")
            qk_l0c = T.alloc_l0c((BR, BC), "float32")
            pv_l0c = T.alloc_l0c((BR, D), "float32")

            s_ub = T.alloc_shared((ROWS, BC), "float32")
            p_ub = T.alloc_shared((ROWS, BC), "bfloat16")
            k_ub = T.alloc_shared((BC, D), "bfloat16")
            v_ub = T.alloc_shared((BC, D), "bfloat16")
            o_tmp_ub = T.alloc_shared((ROWS, D), "float32")
            o_ub = T.alloc_shared((ROWS, D), "float32")
            o_out_ub = T.alloc_shared((ROWS, D), "bfloat16")
            m_ub = T.alloc_shared((VL,), "float32")
            l_ub = T.alloc_shared((VL,), "float32")
            alpha_ub = T.alloc_shared((VL,), "float32")
            mask_ub = T.alloc_shared((BC,), "float32")
            sl_ub = T.alloc_shared((BC,), "int32")
            min_sl_ub = T.alloc_shared((64,), "int32")

            T.annotate_buffer_versions(
                {
                    k_l1: 2,
                    v_l1: 2,
                }
            )

            total_units = R_s * HKV * Q_SPLITS * SPLITS_s
            iters = (total_units + num_blocks - 1) // num_blocks
            for it in T.serial(iters):
                tid = bx + it * num_blocks
                if tid < total_units:
                    split = tid % SPLITS_s
                    unit = tid // SPLITS_s
                    q_split = unit % Q_SPLITS
                    rk = unit // Q_SPLITS
                    row = rk // HKV
                    kv_head = rk % HKV
                    q_head0 = (kv_head * Q_SPLITS + q_split) * GROUP

                    with T.SimdVF():
                        m32 = S.pset(32, "PAT_ALL")
                        z = S.vdup(T.float32(0.0), "float32", m32)
                        zb = S.vcvt(z, "bfloat16", m32)
                        neg_inf = S.vdup(-T.infinity("float32"), "float32", m32)
                        S.vsts(m_ub[0], neg_inf, m32, "NORM_B32")
                        S.vsts(l_ub[0], z, m32, "NORM_B32")
                        for r in range(ROWS):
                            S.vsts(p_ub[r, 0], zb, m32, "PK_B32")
                        for r in range(GROUP):
                            for c in range(0, D, VL):
                                S.vsts(o_ub[r, c], z, m32, "NORM_B32")

                    # Direct GM -> L1 Q load (no UB round-trip)
                    T.copy(
                        Q[row, q_head0 : q_head0 + GROUP, 0:D],
                        q_l1[0:GROUP, 0:D],
                    )

                    act_t = ActiveTiles[row]
                    ctg_t = ContigTiles[row]
                    t_start = split * TILES_PER_SPLIT
                    t_end = T.max(t_start, T.min(t_start + TILES_PER_SPLIT, act_t))
                    c_end = T.max(t_start, T.min(t_end, ctg_t))

                    # Loop 1: 2-stage pipelined leading contiguous 64-slot tiles (Cube QK + Cube PV)
                    for dt in T.Pipelined(c_end - t_start, num_stages=2):
                        t = t_start + dt
                        s0 = TileBase[row, t]
                        T.copy(K[s0 : s0 + BC, kv_head, 0:D], k_l1)
                        T.copy(q_l1, q_l0a)
                        T.copy(k_l1, k_l0b)
                        T.gemm(q_l0a, k_l0b, qk_l0c, transpose_B=True, clear_accum=True)
                        T.copy(qk_l0c, s_ub)
                        T.copy(V[s0 : s0 + BC, kv_head, 0:D], v_l1, transpose=True)
                        with T.SimdVF():
                            m32 = S.pset(32, "PAT_ALL")
                            m_one = S.pset(32, "PAT_VL1")
                            z = S.vdup(T.float32(0.0), "float32", m32)
                            neg_inf = S.vdup(-T.infinity("float32"), "float32", m32)
                            nan_v = S.vdiv(z, z, m32)
                            for r in range(GROUP):
                                sv = S.vmuls(S.vld(s_ub[r, 0], "NORM"), scale_s, m32)
                                is_ninf = S.vcmp(sv, neg_inf, m32, op="eq")
                                sv = S.vsel(nan_v, sv, is_ninf)
                                tmax = S.vdupv(S.vcmax(sv, m32), m32)
                                old_m = S.vld(m_ub[r], "BRC_B32")
                                nxt_m = S.vmax(old_m, tmax, m32)
                                is_m_ninf = S.vcmp(nxt_m, neg_inf, m32, op="eq")
                                safe_m = S.vsel(z, nxt_m, is_m_ninf)
                                corr = S.vexpdif(old_m, safe_m, m32)
                                w = S.vexpdif(sv, safe_m, m32)
                                rsum = S.vcadd(w, m32)
                                old_l = S.vld(l_ub[r], "BRC_B32")
                                new_l = S.vadd(S.vmul(old_l, corr, m32), rsum, m32)
                                S.vsts(m_ub[r], nxt_m, m_one, "ONEPT_B32")
                                S.vsts(l_ub[r], new_l, m_one, "ONEPT_B32")
                                S.vsts(alpha_ub[r], corr, m_one, "ONEPT_B32")
                                S.vsts(
                                    p_ub[r, 0],
                                    S.vcvt(w, "bfloat16", m32, sat=False),
                                    m32,
                                    "PK_B32",
                                )
                        T.copy(p_ub, p_l1)
                        T.copy(p_l1, p_l0a)
                        T.copy(v_l1, v_l0b)
                        T.gemm(p_l0a, v_l0b, pv_l0c, transpose_B=True, clear_accum=True)
                        T.copy(pv_l0c, o_tmp_ub)
                        with T.SimdVF():
                            m32 = S.pset(32, "PAT_ALL")
                            for r in range(GROUP):
                                corr = S.vld(alpha_ub[r], "BRC_B32")
                                for c in range(0, D, VL):
                                    prev = S.vld(o_ub[r, c], "NORM")
                                    cur = S.vld(o_tmp_ub[r, c], "NORM")
                                    S.vsts(
                                        o_ub[r, c],
                                        S.vadd(S.vmul(prev, corr, m32), cur, m32),
                                        m32,
                                        "NORM_B32",
                                    )

                    # Loop 2: Unified Cube QK + Cube PV (L1->L0B transpose) for
                    # sparse 4-slot QSA bursts, non-leading contiguous, and partial tail.
                    for dt in T.serial(t_end - c_end):
                        t = c_end + dt
                        tb = TileBase[row, t]
                        if tb != -2:
                            c0 = t * BC
                            rem = T.min(BC, W_s - c0)
                            if tb >= 0:
                                T.copy(K[tb : tb + BC, kv_head, 0:D], k_ub)
                                T.copy(V[tb : tb + BC, kv_head, 0:D], v_ub)
                                with T.SimdVF():
                                    m32 = S.pset(32, "PAT_ALL")
                                    S.vsts(
                                        mask_ub[0],
                                        S.vdup(T.float32(1.0), "float32", m32),
                                        m32,
                                        "NORM_B32",
                                    )
                            else:
                                if rem == BC:
                                    T.copy(Slots[row, c0 : c0 + BC], sl_ub)
                                else:
                                    for k in T.serial(BC):
                                        if k < rem:
                                            sl_ub[k] = Slots[row, c0 + k]
                                        else:
                                            sl_ub[k] = -1
                                with T.SimdVF():
                                    m32 = S.pset(32, "PAT_ALL")
                                    m1 = S.pset(32, "PAT_VL1")
                                    sv_i = S.vld(sl_ub[0], "NORM")
                                    z_i = S.vdup(T.int32(0), "int32", m32)
                                    is_v = S.vcmp(sv_i, z_i, m32, op="ge")
                                    z_f = S.vdup(T.float32(0.0), "float32", m32)
                                    o_f = S.vdup(T.float32(1.0), "float32", m32)
                                    S.vsts(
                                        mask_ub[0],
                                        S.vsel(o_f, z_f, is_v),
                                        m32,
                                        "NORM_B32",
                                    )
                                    S.vsts(
                                        min_sl_ub[0],
                                        S.vcmin(sv_i, m32),
                                        m1,
                                        "ONEPT_B32",
                                    )

                                # Skip UB zeroing on full-valid 64-slot tiles; zero v_ub
                                # only when invalid/padding slots exist (anomaly safety).
                                if min_sl_ub[0] < 0:
                                    with T.SimdVF():
                                        m32 = S.pset(32, "PAT_ALL")
                                        zb = S.vcvt(
                                            S.vdup(T.float32(0.0), "float32", m32),
                                            "bfloat16",
                                            m32,
                                        )
                                        for r in range(BC):
                                            for c in range(0, D, VL):
                                                S.vsts(v_ub[r, c], zb, m32, "PK_B32")

                                full_g4 = rem // 4
                                for g4 in T.serial(full_g4):
                                    b = g4 * 4
                                    s0 = sl_ub[b]
                                    if (
                                        s0 >= 0
                                        and sl_ub[b + 1] == s0 + 1
                                        and sl_ub[b + 2] == s0 + 2
                                        and sl_ub[b + 3] == s0 + 3
                                    ):
                                        T.copy(
                                            K[s0 : s0 + 4, kv_head, 0:D],
                                            k_ub[b : b + 4, 0:D],
                                        )
                                        T.copy(
                                            V[s0 : s0 + 4, kv_head, 0:D],
                                            v_ub[b : b + 4, 0:D],
                                        )
                                    else:
                                        for kk in T.serial(4):
                                            sk = sl_ub[b + kk]
                                            if sk >= 0:
                                                T.copy(
                                                    K[sk, kv_head, 0:D],
                                                    k_ub[b + kk, 0:D],
                                                )
                                                T.copy(
                                                    V[sk, kv_head, 0:D],
                                                    v_ub[b + kk, 0:D],
                                                )
                                for k in T.serial(rem - full_g4 * 4):
                                    idx_k = full_g4 * 4 + k
                                    sk = sl_ub[idx_k]
                                    if sk >= 0:
                                        T.copy(K[sk, kv_head, 0:D], k_ub[idx_k, 0:D])
                                        T.copy(V[sk, kv_head, 0:D], v_ub[idx_k, 0:D])

                            T.copy(k_ub, k_sp_l1)
                            T.copy(q_l1, q_l0a)
                            T.copy(k_sp_l1, k_l0b)
                            T.gemm(
                                q_l0a,
                                k_l0b,
                                qk_l0c,
                                transpose_B=True,
                                clear_accum=True,
                            )
                            T.copy(qk_l0c, s_ub)
                            T.copy(v_ub, v_sp_l1)
                            with T.SimdVF():
                                m32 = S.pset(32, "PAT_ALL")
                                m_one = S.pset(32, "PAT_VL1")
                                z = S.vdup(T.float32(0.0), "float32", m32)
                                neg_inf = S.vdup(-T.infinity("float32"), "float32", m32)
                                nan_v = S.vdiv(z, z, m32)
                                mv = S.vld(mask_ub[0], "NORM")
                                is_valid = S.vcmp(mv, z, m32, op="gt")
                                for r in range(GROUP):
                                    sv = S.vmuls(
                                        S.vld(s_ub[r, 0], "NORM"), scale_s, m32
                                    )
                                    is_ninf = S.vcmp(sv, neg_inf, m32, op="eq")
                                    sv = S.vsel(nan_v, sv, is_ninf)
                                    sv = S.vsel(sv, neg_inf, is_valid)
                                    tmax = S.vdupv(S.vcmax(sv, m32), m32)
                                    old_m = S.vld(m_ub[r], "BRC_B32")
                                    nxt_m = S.vmax(old_m, tmax, m32)
                                    is_m_ninf = S.vcmp(nxt_m, neg_inf, m32, op="eq")
                                    safe_m = S.vsel(z, nxt_m, is_m_ninf)
                                    corr = S.vexpdif(old_m, safe_m, m32)
                                    w = S.vsel(S.vexpdif(sv, safe_m, m32), z, is_valid)
                                    rsum = S.vcadd(w, m32)
                                    old_l = S.vld(l_ub[r], "BRC_B32")
                                    new_l = S.vadd(S.vmul(old_l, corr, m32), rsum, m32)
                                    S.vsts(m_ub[r], nxt_m, m_one, "ONEPT_B32")
                                    S.vsts(l_ub[r], new_l, m_one, "ONEPT_B32")
                                    S.vsts(alpha_ub[r], corr, m_one, "ONEPT_B32")
                                    S.vsts(
                                        p_ub[r, 0],
                                        S.vcvt(w, "bfloat16", m32, sat=False),
                                        m32,
                                        "PK_B32",
                                    )

                            T.copy(p_ub, p_l1)
                            T.copy(p_l1, p_l0a)
                            T.copy(v_sp_l1, v_l0b, transpose=True)
                            T.gemm(
                                p_l0a,
                                v_l0b,
                                pv_l0c,
                                transpose_B=True,
                                clear_accum=True,
                            )
                            T.copy(pv_l0c, o_tmp_ub)

                            with T.SimdVF():
                                m32 = S.pset(32, "PAT_ALL")
                                for r in range(GROUP):
                                    corr = S.vld(alpha_ub[r], "BRC_B32")
                                    for c in range(0, D, VL):
                                        prev = S.vld(o_ub[r, c], "NORM")
                                        cur = S.vld(o_tmp_ub[r, c], "NORM")
                                        S.vsts(
                                            o_ub[r, c],
                                            S.vadd(S.vmul(prev, corr, m32), cur, m32),
                                            m32,
                                            "NORM_B32",
                                        )

                    if not use_split:
                        with T.SimdVF():
                            m32 = S.pset(32, "PAT_ALL")
                            z = S.vdup(T.float32(0.0), "float32", m32)
                            one = S.vdup(T.float32(1.0), "float32", m32)
                            for r in range(GROUP):
                                denom = S.vld(l_ub[r], "BRC_B32")
                                is_pos = S.vcmp(denom, z, m32, op="gt")
                                safe_d = S.vsel(denom, one, is_pos)
                                for c in range(0, D, VL):
                                    yv = S.vdiv(S.vld(o_ub[r, c], "NORM"), safe_d, m32)
                                    S.vsts(
                                        o_out_ub[r, c],
                                        S.vcvt(yv, "bfloat16", m32, sat=False),
                                        m32,
                                        "PK_B32",
                                    )
                        T.copy(
                            o_out_ub[0:GROUP, 0:D],
                            Out[row, q_head0 : q_head0 + GROUP, 0:D],
                        )
                    else:
                        for r in T.serial(GROUP):
                            pidx = (unit * GROUP + r) * SPLITS_s + split
                            T.copy(o_ub[r, 0:D], Partial[pidx, 0:D])
                            Maxima[pidx] = m_ub[r]
                            Sums[pidx] = l_ub[r]

    return tilelang.compile(main, target="ascend")


@lru_cache(None)
def _compile_merge(dim: int, num_blocks: int):
    D = dim
    VL = _VL
    D_VECS = D // VL

    @T.prim_func
    def main(
        Partial: T.Tensor((T.dynamic("ITEMS"), T.dynamic("SP"), D), "float32"),
        Maxima: T.Tensor((T.dynamic("ITEMS"), T.dynamic("SP")), "float32"),
        Sums: T.Tensor((T.dynamic("ITEMS"), T.dynamic("SP")), "float32"),
        Out: T.Tensor((T.dynamic("ITEMS"), D), "bfloat16"),
        ITEMS_s: T.int32,
        SPLITS_s: T.int32,
    ):
        with T.Kernel(num_blocks) as bx:
            p_ub = T.alloc_shared((_MAX_SPLITS, D), "float32")
            m_ub = T.alloc_shared((VL,), "float32")
            s_ub = T.alloc_shared((VL,), "float32")
            f_ub = T.alloc_shared((VL,), "float32")
            out_ub = T.alloc_shared((D,), "bfloat16")
            iters = (ITEMS_s + num_blocks - 1) // num_blocks
            for it in T.serial(iters):
                item = bx + it * num_blocks
                if item < ITEMS_s:
                    T.copy(Partial[item, 0:SPLITS_s, 0:D], p_ub[0:SPLITS_s, 0:D])
                    for sp in T.serial(SPLITS_s):
                        m_ub[sp] = Maxima[item, sp]
                        s_ub[sp] = Sums[item, sp]
                    with T.SimdVF():
                        m32 = S.pset(32, "PAT_ALL")
                        m_sp = S.update_mask(SPLITS_s, 32)
                        z = S.vdup(T.float32(0.0), "float32", m32)
                        one = S.vdup(T.float32(1.0), "float32", m32)
                        neg_inf = S.vdup(-T.infinity("float32"), "float32", m32)
                        mv = S.vld(m_ub[0], "NORM")
                        sv = S.vld(s_ub[0], "NORM")
                        gmax = S.vdupv(S.vcmax(mv, m_sp), m32)
                        safe_gm = S.vsel(z, gmax, S.vcmp(gmax, neg_inf, m32, op="eq"))
                        fac = S.vexpdif(mv, safe_gm, m_sp)
                        S.vsts(f_ub[0], fac, m32, "NORM_B32")
                        denom = S.vdupv(S.vcadd(S.vmul(sv, fac, m_sp), m_sp), m32)
                        safe_d = S.vsel(denom, one, S.vcmp(denom, z, m32, op="gt"))
                        S.mem_bar("VST_VLD")
                        acc = S.alloc_local((D_VECS,), "float32")
                        for c in T.unroll(D_VECS):
                            acc[c] = S.vdup(T.float32(0.0), "float32", m32)
                        for sp in range(SPLITS_s):
                            fb = S.vld(f_ub[sp], "BRC_B32")
                            for c in T.unroll(D_VECS):
                                S.vmula(
                                    acc[c], S.vld(p_ub[sp, c * VL], "NORM"), fb, m32
                                )
                        for c in T.unroll(D_VECS):
                            yv = S.vdiv(acc[c], safe_d, m32)
                            S.vsts(
                                out_ub[c * VL],
                                S.vcvt(yv, "bfloat16", m32, sat=False),
                                m32,
                                "PK_B32",
                            )
                    T.copy(out_ub, Out[item, 0:D])

    return tilelang.compile(main, target="ascend")


def _choose_splits(units: int, num_tiles: int, num_aic: int) -> int:
    if units == 1:
        splits = 16
    elif units == 2:
        splits = min(14, num_aic // 2)
    elif units <= 16:
        splits = 7 if num_aic % 7 == 0 else 4
    elif units <= 32:
        splits = 4
    else:
        return 1
    return max(1, min(splits, _MAX_SPLITS, num_tiles))


def sparse_attention(q, k, v, slots, softmax_scale=None):
    """Compute sparse GQA over physical KV slots via TileLang-Ascend."""
    if softmax_scale is not None and not isinstance(softmax_scale, (int, float)):
        raise TypeError("softmax_scale must be a Python number or None")
    if not can_run_sparse_attention(q, k, v, slots):
        raise ValueError("Unsupported NPU sparse attention tensor configuration")

    rows, heads, dim = q.shape
    width = slots.shape[1]
    if rows == 0 or k.shape[0] == 0 or width == 0:
        return torch.zeros(q.shape, dtype=q.dtype, device=q.device)

    scale = float(softmax_scale if softmax_scale else dim**-0.5)
    kv_heads = k.shape[1]
    group = heads // kv_heads
    sub_group = _choose_sub_group(group)
    q_splits = group // sub_group
    num_tiles = (width + 63) // 64

    q_c = q if q.is_contiguous() else q.contiguous()
    slots_c = slots if slots.is_contiguous() else slots.contiguous()

    dev_idx = q.device.index or 0
    num_aic, num_aiv = get_npu_core_counts(dev_idx)
    units = rows * kv_heads * q_splits
    splits = _choose_splits(units, num_tiles, num_aic)
    tiles_per_split = (num_tiles + splits - 1) // splits

    active_tiles = torch.empty((rows,), dtype=torch.int32, device=q.device)
    contig_tiles = torch.empty((rows,), dtype=torch.int32, device=q.device)
    tile_base = torch.empty((rows, num_tiles), dtype=torch.int32, device=q.device)
    output = torch.empty(q.shape, dtype=q.dtype, device=q.device)

    k_scan = _compile_scan(num_aiv)
    k_scan(slots_c, active_tiles, contig_tiles, tile_base, rows, width, num_tiles)

    if splits == 1:
        # Allocate tiny per-call dummy buffers (never written when splits == 1)
        # instead of process-caching NPU tensors, keeping NPUGraph capture safe.
        dummy_p = torch.empty((1, dim), dtype=torch.float32, device=q.device)
        dummy_m = torch.empty((1,), dtype=torch.float32, device=q.device)
        k_qsa = _compile_qsa_cube(sub_group, q_splits, kv_heads, dim, False, num_aic)
        k_qsa(
            q_c,
            k,
            v,
            slots_c,
            active_tiles,
            contig_tiles,
            tile_base,
            output,
            dummy_p,
            dummy_m,
            dummy_m,
            rows,
            width,
            1,
            tiles_per_split,
            scale,
        )
    else:
        items = units * sub_group
        partial = torch.empty(
            (items * splits, dim), dtype=torch.float32, device=q.device
        )
        maxima = torch.empty((items * splits,), dtype=torch.float32, device=q.device)
        sums = torch.empty((items * splits,), dtype=torch.float32, device=q.device)
        k_qsa = _compile_qsa_cube(sub_group, q_splits, kv_heads, dim, True, num_aic)
        k_qsa(
            q_c,
            k,
            v,
            slots_c,
            active_tiles,
            contig_tiles,
            tile_base,
            output,
            partial,
            maxima,
            sums,
            rows,
            width,
            splits,
            tiles_per_split,
            scale,
        )
        k_merge = _compile_merge(dim, num_aiv)
        k_merge(
            partial.view(items, splits, dim),
            maxima.view(items, splits),
            sums.view(items, splits),
            output.view(items, dim),
            items,
            splits,
        )
    return output
