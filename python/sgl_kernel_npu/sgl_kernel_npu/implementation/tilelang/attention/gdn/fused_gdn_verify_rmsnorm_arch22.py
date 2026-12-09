"""TileLang-MLIR-Ascend (target="npuir") 3-in-1 Fused GDN Speculative Verify + Gated RMSNorm for Ascend 910B (arch22)."""

from functools import lru_cache
from typing import Optional

import torch

from .....operators.attention.gdn.fused_gdn_verify_rmsnorm import (
    can_run_fused_gdn_verify_rmsnorm,
)
from ._npuir_common import (
    DTYPE_TO_TL,
    CachedNpuirKernel,
    compile_npuir_kernel_isolated,
    get_arch22_aiv_count,
)

_D = 128
_TILE_V = 32
_NUM_TILES_V = _D // _TILE_V


def _build_gdn_verify_arch22_jit(
    nk: int,
    nv: int,
    k_ver: int,
    ssm_dtype: str,
    a_log_dtype: str,
    dt_bias_dtype: str,
    norm_weight_dtype: str,
    conv_bias_dtype: str,
    apply_norm: bool,
    has_conv_bias: bool,
    has_qsl: bool,
    use_sigmoid_gate: bool,
    in_cols: int,
    scale_val: float,
    eps_val: float,
    norm_eps: float,
    num_cores: int,
):
    import tilelang
    import tilelang.language as T

    g_ratio = nv // nk
    qkv_dim = (2 * nk + nv) * _D
    v_dim = nv * _D
    win_len = k_ver + 2
    c0 = win_len - 3
    inv_d = 1.0 / float(_D)

    @tilelang.jit(target="npuir")
    def kernel_factory():
        bs = T.symbolic("bs")
        total_rows = T.symbolic("total_rows")
        num_conv_slots = T.symbolic("num_conv_slots")
        num_ssm_slots = T.symbolic("num_ssm_slots")
        qsl_len = T.symbolic("qsl_len")

        @T.prim_func
        def main(
            qkvz: T.Tensor[(total_rows, in_cols), "bfloat16"],
            ba: T.Tensor[(total_rows, 2 * nv), "bfloat16"],
            conv_weights_t: T.Tensor[(4, qkv_dim), "bfloat16"],
            conv_states: T.Tensor[(num_conv_slots, win_len, qkv_dim), "bfloat16"],
            ssm_states: T.Tensor[(num_ssm_slots, nv, _D, _D), ssm_dtype],
            cache_indices: T.Tensor[(bs,), "int32"],
            query_start_loc: T.Tensor[(qsl_len,), "int32"],
            A_log: T.Tensor[(nv,), a_log_dtype],
            dt_bias: T.Tensor[(nv,), dt_bias_dtype],
            norm_weight: T.Tensor[(_D,), norm_weight_dtype],
            conv_bias: T.Tensor[(qkv_dim,), conv_bias_dtype],
            out: T.Tensor[(total_rows, v_dim), "bfloat16"],
            rec_k: T.Tensor[(bs, k_ver, nk, _D), "bfloat16"],
            rec_v: T.Tensor[(bs, k_ver, nv, _D), "bfloat16"],
            rec_g: T.Tensor[(bs, k_ver, nv), "float32"],
        ):
            with T.Kernel(num_cores, is_npu=True) as (cid, _):
                # 1D conv / norm UB buffers
                s0_bf16 = T.alloc_ub((1, _D), "bfloat16")
                s1_bf16 = T.alloc_ub((1, _D), "bfloat16")
                s2_bf16 = T.alloc_ub((1, _D), "bfloat16")
                x_bf16 = T.alloc_ub((1, _D), "bfloat16")
                w0_f32 = T.alloc_ub((1, _D), "float32")
                w1_f32 = T.alloc_ub((1, _D), "float32")
                w2_f32 = T.alloc_ub((1, _D), "float32")
                w3_f32 = T.alloc_ub((1, _D), "float32")
                w_bf16 = T.alloc_ub((1, _D), "bfloat16")
                cb_bf16 = T.alloc_ub((1, _D), "bfloat16")
                cb_f32 = T.alloc_ub((1, _D), "float32")
                nw_bf16 = T.alloc_ub((1, _D), "bfloat16")
                nw_f32 = T.alloc_ub((1, _D), "float32")

                s0_f32 = T.alloc_ub((1, _D), "float32")
                s1_f32 = T.alloc_ub((1, _D), "float32")
                s2_f32 = T.alloc_ub((1, _D), "float32")
                xf_f32 = T.alloc_ub((1, _D), "float32")
                acc_f32 = T.alloc_ub((1, _D), "float32")
                tmp_f32 = T.alloc_ub((1, _D), "float32")
                sig_f32 = T.alloc_ub((1, _D), "float32")
                z_bf16 = T.alloc_ub((1, _D), "bfloat16")
                out_bf16 = T.alloc_ub((1, _D), "bfloat16")
                zero_bf16 = T.alloc_ub((1, _D), "bfloat16")

                ss_1 = T.alloc_ub((1, 1), "float32")
                sc_1 = T.alloc_ub((1, 1), "float32")
                rg_1 = T.alloc_ub((1, 1), "float32")
                zero_rg_1 = T.alloc_ub((1, 1), "float32")

                # Per-step vectors in UB across k_ver steps
                q_all = T.alloc_ub((k_ver, _D), "float32")
                k_all = T.alloc_ub((k_ver, _D), "float32")
                v_all = T.alloc_ub((k_ver, _D), "float32")
                rv_all = T.alloc_ub((k_ver, _D), "float32")
                o_all = T.alloc_ub((k_ver, _D), "float32")
                decay_arr = T.alloc_ub((k_ver, 1), "float32")
                beta_arr = T.alloc_ub((k_ver, 1), "float32")

                # 2D SSM tile buffers
                s_f32 = T.alloc_ub((_TILE_V, _D), "float32")
                tmp_2d = T.alloc_ub((_TILE_V, _D), "float32")
                vec_brc = T.alloc_ub((_TILE_V, _D), "float32")
                s_bf16 = T.alloc_ub((_TILE_V, _D), "bfloat16")
                v_tile = T.alloc_ub((_TILE_V, 1), "float32")
                vhat_tile = T.alloc_ub((_TILE_V, 1), "float32")
                o_tile = T.alloc_ub((_TILE_V, 1), "float32")

                T.npuir_clear(zero_bf16)
                T.npuir_clear(zero_rg_1)
                if apply_norm:
                    if norm_weight_dtype == "bfloat16":
                        T.copy(norm_weight[0], nw_bf16)
                        T.npuir_cast(nw_bf16, nw_f32)
                    else:
                        T.copy(norm_weight[0], nw_f32)

                total_tasks = bs * nk
                num_iters = (total_tasks + num_cores - 1) // num_cores
                for it in T.serial(num_iters):
                    tid = cid + it * num_cores
                    if tid < total_tasks:
                        b = tid // nk
                        hk = tid % nk
                        slot = cache_indices[b]
                        valid_conv = (slot >= 0) and (
                            (not has_qsl)
                            or (query_start_loc[b + 1] > query_start_loc[b])
                        )
                        tok_base = b * k_ver
                        if not valid_conv:
                            for t in T.serial(k_ver):
                                T.copy(zero_bf16, rec_k[b, t, hk, 0])
                                for g_idx in T.serial(g_ratio):
                                    hv = hk * g_ratio + g_idx
                                    T.copy(zero_bf16, rec_v[b, t, hv, 0])
                                    T.copy(zero_rg_1, rec_g[b, t, hv])
                                    T.copy(zero_bf16, out[tok_base + t, hv * _D])
                        else:

                            # --- 1. Q Conv1d(k=4) across k_ver steps + L2Norm ---
                            q_col = hk * _D
                            T.copy(conv_weights_t[0, q_col], w_bf16)
                            T.npuir_cast(w_bf16, w0_f32)
                            T.copy(conv_weights_t[1, q_col], w_bf16)
                            T.npuir_cast(w_bf16, w1_f32)
                            T.copy(conv_weights_t[2, q_col], w_bf16)
                            T.npuir_cast(w_bf16, w2_f32)
                            T.copy(conv_weights_t[3, q_col], w_bf16)
                            T.npuir_cast(w_bf16, w3_f32)
                            if has_conv_bias:
                                if conv_bias_dtype == "bfloat16":
                                    T.copy(conv_bias[q_col], cb_bf16)
                                    T.npuir_cast(cb_bf16, cb_f32)
                                else:
                                    T.copy(conv_bias[q_col], cb_f32)

                            if valid_conv:
                                T.copy(conv_states[slot, c0, q_col], s0_bf16)
                                T.copy(conv_states[slot, c0 + 1, q_col], s1_bf16)
                                T.copy(conv_states[slot, c0 + 2, q_col], s2_bf16)
                                T.copy(s1_bf16, conv_states[slot, 0, q_col])
                                T.copy(s2_bf16, conv_states[slot, 1, q_col])
                                T.npuir_cast(s0_bf16, s0_f32)
                                T.npuir_cast(s1_bf16, s1_f32)
                                T.npuir_cast(s2_bf16, s2_f32)
                            else:
                                T.npuir_clear(s0_f32)
                                T.npuir_clear(s1_f32)
                                T.npuir_clear(s2_f32)

                            for t in T.serial(k_ver):
                                T.copy(qkvz[tok_base + t, q_col], x_bf16)
                                if valid_conv:
                                    T.copy(x_bf16, conv_states[slot, 2 + t, q_col])
                                T.npuir_cast(x_bf16, xf_f32)

                                T.npuir_mul(s0_f32, w0_f32, acc_f32)
                                T.npuir_mul(s1_f32, w1_f32, tmp_f32)
                                T.npuir_add(acc_f32, tmp_f32, acc_f32)
                                T.npuir_mul(s2_f32, w2_f32, tmp_f32)
                                T.npuir_add(acc_f32, tmp_f32, acc_f32)
                                T.npuir_mul(xf_f32, w3_f32, tmp_f32)
                                T.npuir_add(acc_f32, tmp_f32, acc_f32)
                                if has_conv_bias:
                                    T.npuir_add(acc_f32, cb_f32, acc_f32)

                                # Shift s0, s1, s2 = s1, s2, xf
                                T.npuir_add(s1_f32, 0.0, s0_f32)
                                T.npuir_add(s2_f32, 0.0, s1_f32)
                                T.npuir_add(xf_f32, 0.0, s2_f32)

                                T.npuir_sigmoid(acc_f32, sig_f32)
                                T.npuir_mul(acc_f32, sig_f32, acc_f32)
                                # Round mixed_qkv to bf16 then L2Norm -> bf16 -> fp32
                                T.npuir_cast(acc_f32, out_bf16)
                                T.npuir_cast(out_bf16, acc_f32)
                                T.npuir_mul(acc_f32, acc_f32, tmp_f32)
                                T.reduce_sum(tmp_f32, ss_1, dim=1)
                                T.npuir_add(ss_1, eps_val, ss_1)
                                T.npuir_rsqrt(ss_1, ss_1)
                                T.npuir_brc(ss_1, tmp_f32)
                                T.npuir_mul(acc_f32, tmp_f32, acc_f32)
                                T.npuir_cast(acc_f32, out_bf16)
                                T.npuir_cast(out_bf16, acc_f32)
                                T.copy(acc_f32, q_all[t, 0])

                            # --- 2. K Conv1d(k=4) across k_ver steps + L2Norm + store rec_k ---
                            k_col = (nk + hk) * _D
                            T.copy(conv_weights_t[0, k_col], w_bf16)
                            T.npuir_cast(w_bf16, w0_f32)
                            T.copy(conv_weights_t[1, k_col], w_bf16)
                            T.npuir_cast(w_bf16, w1_f32)
                            T.copy(conv_weights_t[2, k_col], w_bf16)
                            T.npuir_cast(w_bf16, w2_f32)
                            T.copy(conv_weights_t[3, k_col], w_bf16)
                            T.npuir_cast(w_bf16, w3_f32)
                            if has_conv_bias:
                                if conv_bias_dtype == "bfloat16":
                                    T.copy(conv_bias[k_col], cb_bf16)
                                    T.npuir_cast(cb_bf16, cb_f32)
                                else:
                                    T.copy(conv_bias[k_col], cb_f32)

                            if valid_conv:
                                T.copy(conv_states[slot, c0, k_col], s0_bf16)
                                T.copy(conv_states[slot, c0 + 1, k_col], s1_bf16)
                                T.copy(conv_states[slot, c0 + 2, k_col], s2_bf16)
                                T.copy(s1_bf16, conv_states[slot, 0, k_col])
                                T.copy(s2_bf16, conv_states[slot, 1, k_col])
                                T.npuir_cast(s0_bf16, s0_f32)
                                T.npuir_cast(s1_bf16, s1_f32)
                                T.npuir_cast(s2_bf16, s2_f32)
                            else:
                                T.npuir_clear(s0_f32)
                                T.npuir_clear(s1_f32)
                                T.npuir_clear(s2_f32)

                            for t in T.serial(k_ver):
                                T.copy(qkvz[tok_base + t, k_col], x_bf16)
                                if valid_conv:
                                    T.copy(x_bf16, conv_states[slot, 2 + t, k_col])
                                T.npuir_cast(x_bf16, xf_f32)

                                T.npuir_mul(s0_f32, w0_f32, acc_f32)
                                T.npuir_mul(s1_f32, w1_f32, tmp_f32)
                                T.npuir_add(acc_f32, tmp_f32, acc_f32)
                                T.npuir_mul(s2_f32, w2_f32, tmp_f32)
                                T.npuir_add(acc_f32, tmp_f32, acc_f32)
                                T.npuir_mul(xf_f32, w3_f32, tmp_f32)
                                T.npuir_add(acc_f32, tmp_f32, acc_f32)
                                if has_conv_bias:
                                    T.npuir_add(acc_f32, cb_f32, acc_f32)

                                T.npuir_add(s1_f32, 0.0, s0_f32)
                                T.npuir_add(s2_f32, 0.0, s1_f32)
                                T.npuir_add(xf_f32, 0.0, s2_f32)

                                T.npuir_sigmoid(acc_f32, sig_f32)
                                T.npuir_mul(acc_f32, sig_f32, acc_f32)
                                T.npuir_cast(acc_f32, out_bf16)
                                T.npuir_cast(out_bf16, acc_f32)
                                T.npuir_mul(acc_f32, acc_f32, tmp_f32)
                                T.reduce_sum(tmp_f32, ss_1, dim=1)
                                T.npuir_add(ss_1, eps_val, ss_1)
                                T.npuir_rsqrt(ss_1, ss_1)
                                T.npuir_brc(ss_1, tmp_f32)
                                T.npuir_mul(acc_f32, tmp_f32, acc_f32)
                                T.npuir_cast(acc_f32, out_bf16)
                                T.copy(out_bf16, rec_k[b, t, hk, 0])
                                T.npuir_cast(out_bf16, acc_f32)
                                T.copy(acc_f32, k_all[t, 0])

                            # --- 3. Loop over g_ratio V heads ---
                            for g_idx in T.serial(g_ratio):
                                hv = hk * g_ratio + g_idx
                                v_col = (2 * nk + hv) * _D

                                T.copy(conv_weights_t[0, v_col], w_bf16)
                                T.npuir_cast(w_bf16, w0_f32)
                                T.copy(conv_weights_t[1, v_col], w_bf16)
                                T.npuir_cast(w_bf16, w1_f32)
                                T.copy(conv_weights_t[2, v_col], w_bf16)
                                T.npuir_cast(w_bf16, w2_f32)
                                T.copy(conv_weights_t[3, v_col], w_bf16)
                                T.npuir_cast(w_bf16, w3_f32)
                                if has_conv_bias:
                                    if conv_bias_dtype == "bfloat16":
                                        T.copy(conv_bias[v_col], cb_bf16)
                                        T.npuir_cast(cb_bf16, cb_f32)
                                    else:
                                        T.copy(conv_bias[v_col], cb_f32)

                                if valid_conv:
                                    T.copy(conv_states[slot, c0, v_col], s0_bf16)
                                    T.copy(conv_states[slot, c0 + 1, v_col], s1_bf16)
                                    T.copy(conv_states[slot, c0 + 2, v_col], s2_bf16)
                                    T.copy(s1_bf16, conv_states[slot, 0, v_col])
                                    T.copy(s2_bf16, conv_states[slot, 1, v_col])
                                    T.npuir_cast(s0_bf16, s0_f32)
                                    T.npuir_cast(s1_bf16, s1_f32)
                                    T.npuir_cast(s2_bf16, s2_f32)
                                else:
                                    T.npuir_clear(s0_f32)
                                    T.npuir_clear(s1_f32)
                                    T.npuir_clear(s2_f32)

                                alog_val = T.cast(A_log[hv], "float32")
                                dt_val = T.cast(dt_bias[hv], "float32")
                                sc_1[0, 0] = alog_val
                                T.npuir_exp(sc_1, sc_1)
                                neg_exp_a = -sc_1[0, 0]

                                g_cum_ub = T.alloc_ub((1, 1), "float32")
                                g_cum_ub[0, 0] = 0.0

                                for t in T.serial(k_ver):
                                    T.copy(qkvz[tok_base + t, v_col], x_bf16)
                                    if valid_conv:
                                        T.copy(x_bf16, conv_states[slot, 2 + t, v_col])
                                    T.npuir_cast(x_bf16, xf_f32)

                                    T.npuir_mul(s0_f32, w0_f32, acc_f32)
                                    T.npuir_mul(s1_f32, w1_f32, tmp_f32)
                                    T.npuir_add(acc_f32, tmp_f32, acc_f32)
                                    T.npuir_mul(s2_f32, w2_f32, tmp_f32)
                                    T.npuir_add(acc_f32, tmp_f32, acc_f32)
                                    T.npuir_mul(xf_f32, w3_f32, tmp_f32)
                                    T.npuir_add(acc_f32, tmp_f32, acc_f32)
                                    if has_conv_bias:
                                        T.npuir_add(acc_f32, cb_f32, acc_f32)

                                    T.npuir_add(s1_f32, 0.0, s0_f32)
                                    T.npuir_add(s2_f32, 0.0, s1_f32)
                                    T.npuir_add(xf_f32, 0.0, s2_f32)

                                    T.npuir_sigmoid(acc_f32, sig_f32)
                                    T.npuir_mul(acc_f32, sig_f32, acc_f32)
                                    T.npuir_cast(acc_f32, out_bf16)
                                    T.npuir_cast(out_bf16, acc_f32)
                                    T.copy(acc_f32, v_all[t, 0])

                                    # Gating for step t
                                    b_val = T.cast(ba[tok_base + t, hv], "float32")
                                    a_val = T.cast(ba[tok_base + t, nv + hv], "float32")
                                    sp_in = a_val + dt_val
                                    if sp_in > 20.0:
                                        sc_1[0, 0] = sp_in
                                    else:
                                        sc_1[0, 0] = sp_in
                                        T.npuir_exp(sc_1, sc_1)
                                        T.npuir_add(sc_1, 1.0, sc_1)
                                        T.npuir_ln(sc_1, sc_1)
                                    g_step = neg_exp_a * sc_1[0, 0]
                                    g_cum_ub[0, 0] = g_cum_ub[0, 0] + g_step
                                    rg_1[0, 0] = g_cum_ub[0, 0]
                                    T.copy(rg_1, rec_g[b, t, hv])

                                    sc_1[0, 0] = g_step
                                    T.npuir_exp(sc_1, sc_1)
                                    decay_arr[t, 0] = sc_1[0, 0]

                                    sc_1[0, 0] = -b_val
                                    T.npuir_exp(sc_1, sc_1)
                                    beta_arr[t, 0] = 1.0 / (1.0 + sc_1[0, 0])

                                # --- 4. Read-only SSM multi-step verify in tiles of _TILE_V ---
                                for tv in T.serial(_NUM_TILES_V):
                                    row0 = tv * _TILE_V
                                    if slot >= 0:
                                        if ssm_dtype == "bfloat16":
                                            T.copy(
                                                ssm_states[slot, hv, row0, 0], s_bf16
                                            )
                                            T.npuir_cast(s_bf16, s_f32)
                                        else:
                                            T.copy(ssm_states[slot, hv, row0, 0], s_f32)
                                    else:
                                        T.npuir_clear(s_f32)

                                    for t in T.serial(k_ver):
                                        dec_t = decay_arr[t, 0]
                                        beta_t = beta_arr[t, 0]
                                        T.npuir_mul(s_f32, dec_t, s_f32)

                                        T.copy(k_all[t, 0], acc_f32)
                                        T.npuir_brc(acc_f32, vec_brc)

                                        T.npuir_mul(s_f32, vec_brc, tmp_2d)
                                        T.reduce_sum(tmp_2d, vhat_tile, dim=1)

                                        T.copy(v_all[t, row0 : row0 + _TILE_V], v_tile)
                                        T.npuir_sub(v_tile, vhat_tile, v_tile)
                                        T.npuir_mul(v_tile, beta_t, v_tile)
                                        T.copy(v_tile, rv_all[t, row0 : row0 + _TILE_V])

                                        T.npuir_brc(v_tile, tmp_2d)
                                        T.npuir_mul(tmp_2d, vec_brc, tmp_2d)
                                        T.npuir_add(s_f32, tmp_2d, s_f32)

                                        T.copy(q_all[t, 0], acc_f32)
                                        T.npuir_brc(acc_f32, vec_brc)
                                        T.npuir_mul(s_f32, vec_brc, tmp_2d)
                                        T.reduce_sum(tmp_2d, o_tile, dim=1)
                                        T.npuir_mul(o_tile, scale_val, o_tile)
                                        T.copy(o_tile, o_all[t, row0 : row0 + _TILE_V])

                                # --- 5. Store rec_v + optional Gated RMSNorm -> out ---
                                for t in T.serial(k_ver):
                                    T.copy(rv_all[t, 0], acc_f32)
                                    T.npuir_cast(acc_f32, out_bf16)
                                    T.copy(out_bf16, rec_v[b, t, hv, 0])

                                    T.copy(o_all[t, 0], acc_f32)

                                    if apply_norm:
                                        T.npuir_mul(acc_f32, acc_f32, tmp_f32)
                                        T.reduce_sum(tmp_f32, ss_1, dim=1)
                                        T.npuir_mul(ss_1, inv_d, ss_1)
                                        T.npuir_add(ss_1, norm_eps, ss_1)
                                        T.npuir_rsqrt(ss_1, ss_1)
                                        T.npuir_brc(ss_1, tmp_f32)
                                        T.npuir_mul(acc_f32, tmp_f32, acc_f32)
                                        T.npuir_mul(acc_f32, nw_f32, acc_f32)

                                        T.copy(
                                            qkvz[tok_base + t, qkv_dim + hv * _D],
                                            z_bf16,
                                        )
                                        T.npuir_cast(z_bf16, tmp_f32)
                                        if use_sigmoid_gate:
                                            T.npuir_sigmoid(tmp_f32, sig_f32)
                                            T.npuir_mul(acc_f32, sig_f32, acc_f32)
                                        else:
                                            T.npuir_sigmoid(tmp_f32, sig_f32)
                                            T.npuir_mul(tmp_f32, sig_f32, tmp_f32)
                                            T.npuir_mul(acc_f32, tmp_f32, acc_f32)

                                    T.npuir_cast(acc_f32, out_bf16)
                                    T.copy(out_bf16, out[tok_base + t, hv * _D])

        return main

    return kernel_factory()


@lru_cache(maxsize=64)
def _compile_gdn_verify_arch22(
    nk: int,
    nv: int,
    k_ver: int,
    ssm_dtype: str,
    a_log_dtype: str,
    dt_bias_dtype: str,
    norm_weight_dtype: str,
    conv_bias_dtype: str,
    apply_norm: bool,
    has_conv_bias: bool,
    has_qsl: bool,
    use_sigmoid_gate: bool,
    in_cols: int,
    scale_val: float,
    eps_val: float,
    norm_eps: float,
    num_cores: int,
    device_idx: int,
) -> CachedNpuirKernel:
    return compile_npuir_kernel_isolated(
        __name__,
        "_build_gdn_verify_arch22_jit",
        dict(
            nk=nk,
            nv=nv,
            k_ver=k_ver,
            ssm_dtype=ssm_dtype,
            a_log_dtype=a_log_dtype,
            dt_bias_dtype=dt_bias_dtype,
            norm_weight_dtype=norm_weight_dtype,
            conv_bias_dtype=conv_bias_dtype,
            apply_norm=apply_norm,
            has_conv_bias=has_conv_bias,
            has_qsl=has_qsl,
            use_sigmoid_gate=use_sigmoid_gate,
            in_cols=in_cols,
            scale_val=scale_val,
            eps_val=eps_val,
            norm_eps=norm_eps,
            num_cores=num_cores,
        ),
        num_cores,
        device_idx,
    )


_DUMMY_CACHE: dict[tuple[torch.device, int, torch.dtype], torch.Tensor] = {}


def _get_dummy(device: torch.device, size: int, dtype: torch.dtype) -> torch.Tensor:
    key = (device, size, dtype)
    t = _DUMMY_CACHE.get(key)
    if t is None:
        t = torch.zeros((size,), device=device, dtype=dtype)
        _DUMMY_CACHE[key] = t
    return t


def fused_gdn_verify_rmsnorm_arch22(
    qkvz: torch.Tensor,
    ba: torch.Tensor,
    conv_weights_t: torch.Tensor,
    conv_states: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    norm_weight: Optional[torch.Tensor],
    *,
    batch_size: int,
    k_ver: int,
    num_k_heads: int,
    num_v_heads: int,
    head_dim: int = 128,
    scale: Optional[float] = None,
    eps: float = 1e-6,
    norm_eps: float = 1e-6,
    activation: str = "silu",
    query_start_loc: Optional[torch.Tensor] = None,
    workspace=None,
    linear_layer_idx: int = 0,
    conv_bias: Optional[torch.Tensor] = None,
):
    """Single-launch 3-in-1 Fused GDN Speculative Verify + Gated RMSNorm on Ascend 910B (arch22)."""
    if not can_run_fused_gdn_verify_rmsnorm(
        qkvz,
        ba,
        conv_weights_t,
        conv_states,
        A_log,
        dt_bias,
        ssm_states,
        cache_indices,
        norm_weight,
        batch_size=batch_size,
        k_ver=k_ver,
        num_k_heads=num_k_heads,
        num_v_heads=num_v_heads,
        head_dim=head_dim,
        query_start_loc=query_start_loc,
        activation=activation,
        conv_bias=conv_bias,
    ):
        raise ValueError(
            "Inputs do not satisfy TileLang arch22 fused_gdn_verify_rmsnorm constraints"
        )

    dev = qkvz.device
    nk = int(num_k_heads)
    nv = int(num_v_heads)
    bs = int(batch_size)
    kv = int(k_ver)
    if bs == 0:
        return (
            torch.empty((0, nv * _D), dtype=qkvz.dtype, device=dev),
            torch.empty((0, kv, nk, _D), dtype=torch.bfloat16, device=dev),
            torch.empty((0, kv, nv, _D), dtype=torch.bfloat16, device=dev),
            torch.empty((0, kv, nv), dtype=torch.float32, device=dev),
        )

    total_rows = bs * kv
    qkv_dim = (2 * nk + nv) * _D
    apply_norm = norm_weight is not None
    has_conv_bias = conv_bias is not None
    has_qsl = (
        query_start_loc is not None
        and query_start_loc.ndim == 1
        and query_start_loc.shape[0] >= bs + 1
    )
    use_sigmoid_gate = str(activation).lower() == "sigmoid" if apply_norm else False
    scale_val = float(_D**-0.5) if scale is None else float(scale)

    qkvz_in = qkvz[:total_rows]
    ba_in = ba[:total_rows]
    idx_slice = cache_indices[:bs]
    idx_i32 = idx_slice if idx_slice.dtype == torch.int32 else idx_slice.to(torch.int32)
    if has_qsl:
        qsl_i32 = (
            query_start_loc
            if query_start_loc.dtype == torch.int32
            else query_start_loc.to(torch.int32)
        )
    else:
        qsl_i32 = _get_dummy(dev, 2, torch.int32)

    nw_arg = norm_weight if apply_norm else _get_dummy(dev, _D, torch.bfloat16)
    cb_arg = conv_bias if has_conv_bias else _get_dummy(dev, qkv_dim, torch.bfloat16)

    out = torch.empty((total_rows, nv * _D), dtype=qkvz.dtype, device=dev)
    if workspace is not None and getattr(workspace, "rec_k_all", None) is not None:
        rec_k = workspace.rec_k_all[linear_layer_idx, :bs]
        rec_v = workspace.rec_v_all[linear_layer_idx, :bs]
        rec_g = workspace.rec_g_all[linear_layer_idx, :bs]
    else:
        rec_k = torch.empty((bs, kv, nk, _D), dtype=torch.bfloat16, device=dev)
        rec_v = torch.empty((bs, kv, nv, _D), dtype=torch.bfloat16, device=dev)
        rec_g = torch.empty((bs, kv, nv), dtype=torch.float32, device=dev)

    num_cores = get_arch22_aiv_count()
    device_idx = int(dev.index if dev.index is not None else torch.npu.current_device())
    kernel = _compile_gdn_verify_arch22(
        nk,
        nv,
        kv,
        DTYPE_TO_TL[ssm_states.dtype],
        DTYPE_TO_TL[A_log.dtype],
        DTYPE_TO_TL[dt_bias.dtype],
        DTYPE_TO_TL[nw_arg.dtype],
        DTYPE_TO_TL[cb_arg.dtype],
        apply_norm,
        has_conv_bias,
        has_qsl,
        use_sigmoid_gate,
        int(qkvz_in.shape[1]),
        scale_val,
        float(eps),
        float(norm_eps),
        num_cores,
        device_idx,
    )
    kernel.launch(
        qkvz_in,
        ba_in,
        conv_weights_t,
        conv_states,
        ssm_states,
        idx_i32,
        qsl_i32,
        A_log,
        dt_bias,
        nw_arg,
        cb_arg,
        out,
        rec_k,
        rec_v,
        rec_g,
    )
    return out, rec_k, rec_v, rec_g
