"""TileLang-MLIR-Ascend (target="npuir") 3-in-1 Fused GDN Decode + Gated RMSNorm for Ascend 910B (arch22)."""

from functools import lru_cache
from typing import Optional

import torch

from .....operators.attention.gdn.fused_gdn_decode_rmsnorm import (
    can_run_fused_gdn_decode_rmsnorm,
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


def _build_gdn_decode_arch22_jit(
    nk: int,
    nv: int,
    win_len: int,
    ssm_dtype: str,
    a_log_dtype: str,
    dt_bias_dtype: str,
    norm_weight_dtype: str,
    conv_bias_dtype: str,
    apply_norm: bool,
    has_conv_bias: bool,
    use_sigmoid_gate: bool,
    in_cols: int,
    scale_val: float,
    norm_eps: float,
    num_cores: int,
):
    import tilelang
    import tilelang.language as T

    g_ratio = nv // nk
    qkv_dim = (2 * nk + nv) * _D
    v_dim = nv * _D
    c0 = win_len - 3
    inv_d = 1.0 / float(_D)

    @tilelang.jit(target="npuir")
    def kernel_factory():
        bs = T.symbolic("bs")
        num_slots = T.symbolic("num_slots")

        @T.prim_func
        def main(
            projected_states_qkvz: T.Tensor[(bs, in_cols), "bfloat16"],
            projected_states_ba: T.Tensor[(bs, 2 * nv), "bfloat16"],
            conv_weights_t: T.Tensor[(4, qkv_dim), "bfloat16"],
            conv_state: T.Tensor[(num_slots, win_len, qkv_dim), "bfloat16"],
            ssm_state: T.Tensor[(num_slots, nv, _D, _D), ssm_dtype],
            cache_indices: T.Tensor[(bs,), "int32"],
            A_log: T.Tensor[(nv,), a_log_dtype],
            dt_bias: T.Tensor[(nv,), dt_bias_dtype],
            norm_weight: T.Tensor[(_D,), norm_weight_dtype],
            conv_bias: T.Tensor[(qkv_dim,), conv_bias_dtype],
            out: T.Tensor[(bs, v_dim), "bfloat16"],
        ):
            with T.Kernel(num_cores, is_npu=True) as (cid, _):
                s0_bf16 = T.alloc_ub((1, _D), "bfloat16")
                s1_bf16 = T.alloc_ub((1, _D), "bfloat16")
                s2_bf16 = T.alloc_ub((1, _D), "bfloat16")
                x_bf16 = T.alloc_ub((1, _D), "bfloat16")
                w_bf16 = T.alloc_ub((1, _D), "bfloat16")
                cb_bf16 = T.alloc_ub((1, _D), "bfloat16")
                nw_bf16 = T.alloc_ub((1, _D), "bfloat16")

                acc_f32 = T.alloc_ub((1, _D), "float32")
                tmp_f32 = T.alloc_ub((1, _D), "float32")
                w_f32 = T.alloc_ub((1, _D), "float32")
                sig_f32 = T.alloc_ub((1, _D), "float32")
                v_f32 = T.alloc_ub((1, _D), "float32")
                o_f32 = T.alloc_ub((1, _D), "float32")
                nw_f32 = T.alloc_ub((1, _D), "float32")
                z_bf16 = T.alloc_ub((1, _D), "bfloat16")
                out_bf16 = T.alloc_ub((1, _D), "bfloat16")
                zero_bf16 = T.alloc_ub((1, _D), "bfloat16")

                ss_1 = T.alloc_ub((1, 1), "float32")
                sc_1 = T.alloc_ub((1, 1), "float32")

                q_brc = T.alloc_ub((_TILE_V, _D), "float32")
                k_brc = T.alloc_ub((_TILE_V, _D), "float32")
                s_f32 = T.alloc_ub((_TILE_V, _D), "float32")
                tmp_2d = T.alloc_ub((_TILE_V, _D), "float32")
                s_bf16 = T.alloc_ub((_TILE_V, _D), "bfloat16")

                v_tile = T.alloc_ub((_TILE_V, 1), "float32")
                vhat_tile = T.alloc_ub((_TILE_V, 1), "float32")
                o_tile = T.alloc_ub((_TILE_V, 1), "float32")

                T.npuir_clear(zero_bf16)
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

                        if slot < 0:
                            for g_idx in T.serial(g_ratio):
                                hv = hk * g_ratio + g_idx
                                T.copy(zero_bf16, out[b, hv * _D])
                        else:
                            # 1. Q Conv1d(k=4) + in-place shift + SiLU + L2Norm * scale
                            q_col = hk * _D
                            T.copy(conv_state[slot, c0, q_col], s0_bf16)
                            T.copy(conv_state[slot, c0 + 1, q_col], s1_bf16)
                            T.copy(conv_state[slot, c0 + 2, q_col], s2_bf16)
                            T.copy(projected_states_qkvz[b, q_col], x_bf16)
                            T.copy(s1_bf16, conv_state[slot, c0, q_col])
                            T.copy(s2_bf16, conv_state[slot, c0 + 1, q_col])
                            T.copy(x_bf16, conv_state[slot, c0 + 2, q_col])

                            T.npuir_cast(s0_bf16, acc_f32)
                            T.copy(conv_weights_t[0, q_col], w_bf16)
                            T.npuir_cast(w_bf16, w_f32)
                            T.npuir_mul(acc_f32, w_f32, acc_f32)

                            T.npuir_cast(s1_bf16, tmp_f32)
                            T.copy(conv_weights_t[1, q_col], w_bf16)
                            T.npuir_cast(w_bf16, w_f32)
                            T.npuir_mul(tmp_f32, w_f32, tmp_f32)
                            T.npuir_add(acc_f32, tmp_f32, acc_f32)

                            T.npuir_cast(s2_bf16, tmp_f32)
                            T.copy(conv_weights_t[2, q_col], w_bf16)
                            T.npuir_cast(w_bf16, w_f32)
                            T.npuir_mul(tmp_f32, w_f32, tmp_f32)
                            T.npuir_add(acc_f32, tmp_f32, acc_f32)

                            T.npuir_cast(x_bf16, tmp_f32)
                            T.copy(conv_weights_t[3, q_col], w_bf16)
                            T.npuir_cast(w_bf16, w_f32)
                            T.npuir_mul(tmp_f32, w_f32, tmp_f32)
                            T.npuir_add(acc_f32, tmp_f32, acc_f32)

                            if has_conv_bias:
                                if conv_bias_dtype == "bfloat16":
                                    T.copy(conv_bias[q_col], cb_bf16)
                                    T.npuir_cast(cb_bf16, tmp_f32)
                                else:
                                    T.copy(conv_bias[q_col], tmp_f32)
                                T.npuir_add(acc_f32, tmp_f32, acc_f32)

                            T.npuir_sigmoid(acc_f32, sig_f32)
                            T.npuir_mul(acc_f32, sig_f32, acc_f32)
                            T.npuir_mul(acc_f32, acc_f32, tmp_f32)
                            T.reduce_sum(tmp_f32, ss_1, dim=1)
                            T.npuir_add(ss_1, 1e-6, ss_1)
                            T.npuir_rsqrt(ss_1, ss_1)
                            T.npuir_mul(ss_1, scale_val, ss_1)
                            T.npuir_brc(ss_1, tmp_f32)
                            T.npuir_mul(acc_f32, tmp_f32, acc_f32)
                            T.npuir_brc(acc_f32, q_brc)

                            # 2. K Conv1d(k=4) + in-place shift + SiLU + L2Norm
                            k_col = (nk + hk) * _D
                            T.copy(conv_state[slot, c0, k_col], s0_bf16)
                            T.copy(conv_state[slot, c0 + 1, k_col], s1_bf16)
                            T.copy(conv_state[slot, c0 + 2, k_col], s2_bf16)
                            T.copy(projected_states_qkvz[b, k_col], x_bf16)
                            T.copy(s1_bf16, conv_state[slot, c0, k_col])
                            T.copy(s2_bf16, conv_state[slot, c0 + 1, k_col])
                            T.copy(x_bf16, conv_state[slot, c0 + 2, k_col])

                            T.npuir_cast(s0_bf16, acc_f32)
                            T.copy(conv_weights_t[0, k_col], w_bf16)
                            T.npuir_cast(w_bf16, w_f32)
                            T.npuir_mul(acc_f32, w_f32, acc_f32)

                            T.npuir_cast(s1_bf16, tmp_f32)
                            T.copy(conv_weights_t[1, k_col], w_bf16)
                            T.npuir_cast(w_bf16, w_f32)
                            T.npuir_mul(tmp_f32, w_f32, tmp_f32)
                            T.npuir_add(acc_f32, tmp_f32, acc_f32)

                            T.npuir_cast(s2_bf16, tmp_f32)
                            T.copy(conv_weights_t[2, k_col], w_bf16)
                            T.npuir_cast(w_bf16, w_f32)
                            T.npuir_mul(tmp_f32, w_f32, tmp_f32)
                            T.npuir_add(acc_f32, tmp_f32, acc_f32)

                            T.npuir_cast(x_bf16, tmp_f32)
                            T.copy(conv_weights_t[3, k_col], w_bf16)
                            T.npuir_cast(w_bf16, w_f32)
                            T.npuir_mul(tmp_f32, w_f32, tmp_f32)
                            T.npuir_add(acc_f32, tmp_f32, acc_f32)

                            if has_conv_bias:
                                if conv_bias_dtype == "bfloat16":
                                    T.copy(conv_bias[k_col], cb_bf16)
                                    T.npuir_cast(cb_bf16, tmp_f32)
                                else:
                                    T.copy(conv_bias[k_col], tmp_f32)
                                T.npuir_add(acc_f32, tmp_f32, acc_f32)

                            T.npuir_sigmoid(acc_f32, sig_f32)
                            T.npuir_mul(acc_f32, sig_f32, acc_f32)
                            T.npuir_mul(acc_f32, acc_f32, tmp_f32)
                            T.reduce_sum(tmp_f32, ss_1, dim=1)
                            T.npuir_add(ss_1, 1e-6, ss_1)
                            T.npuir_rsqrt(ss_1, ss_1)
                            T.npuir_brc(ss_1, tmp_f32)
                            T.npuir_mul(acc_f32, tmp_f32, acc_f32)
                            T.npuir_brc(acc_f32, k_brc)

                            # 3. Per-V-head Conv1d + Gating + SSM Delta Rule + Optional Gated RMSNorm
                            for g_idx in T.serial(g_ratio):
                                hv = hk * g_ratio + g_idx
                                v_col = (2 * nk + hv) * _D

                                T.copy(conv_state[slot, c0, v_col], s0_bf16)
                                T.copy(conv_state[slot, c0 + 1, v_col], s1_bf16)
                                T.copy(conv_state[slot, c0 + 2, v_col], s2_bf16)
                                T.copy(projected_states_qkvz[b, v_col], x_bf16)
                                T.copy(s1_bf16, conv_state[slot, c0, v_col])
                                T.copy(s2_bf16, conv_state[slot, c0 + 1, v_col])
                                T.copy(x_bf16, conv_state[slot, c0 + 2, v_col])

                                T.npuir_cast(s0_bf16, v_f32)
                                T.copy(conv_weights_t[0, v_col], w_bf16)
                                T.npuir_cast(w_bf16, w_f32)
                                T.npuir_mul(v_f32, w_f32, v_f32)

                                T.npuir_cast(s1_bf16, tmp_f32)
                                T.copy(conv_weights_t[1, v_col], w_bf16)
                                T.npuir_cast(w_bf16, w_f32)
                                T.npuir_mul(tmp_f32, w_f32, tmp_f32)
                                T.npuir_add(v_f32, tmp_f32, v_f32)

                                T.npuir_cast(s2_bf16, tmp_f32)
                                T.copy(conv_weights_t[2, v_col], w_bf16)
                                T.npuir_cast(w_bf16, w_f32)
                                T.npuir_mul(tmp_f32, w_f32, tmp_f32)
                                T.npuir_add(v_f32, tmp_f32, v_f32)

                                T.npuir_cast(x_bf16, tmp_f32)
                                T.copy(conv_weights_t[3, v_col], w_bf16)
                                T.npuir_cast(w_bf16, w_f32)
                                T.npuir_mul(tmp_f32, w_f32, tmp_f32)
                                T.npuir_add(v_f32, tmp_f32, v_f32)

                                if has_conv_bias:
                                    if conv_bias_dtype == "bfloat16":
                                        T.copy(conv_bias[v_col], cb_bf16)
                                        T.npuir_cast(cb_bf16, tmp_f32)
                                    else:
                                        T.copy(conv_bias[v_col], tmp_f32)
                                    T.npuir_add(v_f32, tmp_f32, v_f32)

                                T.npuir_sigmoid(v_f32, sig_f32)
                                T.npuir_mul(v_f32, sig_f32, v_f32)

                                # Gating
                                b_val = T.cast(projected_states_ba[b, hv], "float32")
                                a_val = T.cast(
                                    projected_states_ba[b, nv + hv], "float32"
                                )
                                alog_val = T.cast(A_log[hv], "float32")
                                dt_val = T.cast(dt_bias[hv], "float32")

                                sp_in = a_val + dt_val
                                if sp_in > 20.0:
                                    sc_1[0, 0] = sp_in
                                else:
                                    sc_1[0, 0] = sp_in
                                    T.npuir_exp(sc_1, sc_1)
                                    T.npuir_add(sc_1, 1.0, sc_1)
                                    T.npuir_ln(sc_1, sc_1)
                                sp_val = sc_1[0, 0]

                                sc_1[0, 0] = alog_val
                                T.npuir_exp(sc_1, sc_1)
                                g_val = -sc_1[0, 0] * sp_val

                                sc_1[0, 0] = g_val
                                T.npuir_exp(sc_1, sc_1)
                                decay_val = sc_1[0, 0]

                                sc_1[0, 0] = -b_val
                                T.npuir_exp(sc_1, sc_1)
                                beta_val = 1.0 / (1.0 + sc_1[0, 0])

                                # Recurrent Gated Delta Rule state update
                                for tv in T.serial(_NUM_TILES_V):
                                    row0 = tv * _TILE_V
                                    if ssm_dtype == "bfloat16":
                                        T.copy(ssm_state[slot, hv, row0, 0], s_bf16)
                                        T.npuir_cast(s_bf16, s_f32)
                                    else:
                                        T.copy(ssm_state[slot, hv, row0, 0], s_f32)

                                    T.npuir_mul(s_f32, decay_val, s_f32)
                                    T.npuir_mul(s_f32, k_brc, tmp_2d)
                                    T.reduce_sum(tmp_2d, vhat_tile, dim=1)

                                    T.copy(v_f32[0, row0 : row0 + _TILE_V], v_tile)
                                    T.npuir_sub(v_tile, vhat_tile, v_tile)
                                    T.npuir_mul(v_tile, beta_val, v_tile)
                                    T.npuir_brc(v_tile, tmp_2d)
                                    T.npuir_mul(tmp_2d, k_brc, tmp_2d)
                                    T.npuir_add(s_f32, tmp_2d, s_f32)

                                    T.npuir_mul(s_f32, q_brc, tmp_2d)
                                    T.reduce_sum(tmp_2d, o_tile, dim=1)

                                    if ssm_dtype == "bfloat16":
                                        T.npuir_cast(s_f32, s_bf16)
                                        T.copy(s_bf16, ssm_state[slot, hv, row0, 0])
                                    else:
                                        T.copy(s_f32, ssm_state[slot, hv, row0, 0])

                                    T.copy(o_tile, o_f32[0, row0 : row0 + _TILE_V])

                                # Optional Gated RMSNorm
                                if apply_norm:
                                    T.npuir_mul(o_f32, o_f32, tmp_f32)
                                    T.reduce_sum(tmp_f32, ss_1, dim=1)
                                    T.npuir_mul(ss_1, inv_d, ss_1)
                                    T.npuir_add(ss_1, norm_eps, ss_1)
                                    T.npuir_rsqrt(ss_1, ss_1)
                                    T.npuir_brc(ss_1, tmp_f32)
                                    T.npuir_mul(o_f32, tmp_f32, o_f32)
                                    T.npuir_mul(o_f32, nw_f32, o_f32)

                                    T.copy(
                                        projected_states_qkvz[b, qkv_dim + hv * _D],
                                        z_bf16,
                                    )
                                    T.npuir_cast(z_bf16, tmp_f32)
                                    if use_sigmoid_gate:
                                        T.npuir_sigmoid(tmp_f32, sig_f32)
                                        T.npuir_mul(o_f32, sig_f32, o_f32)
                                    else:
                                        T.npuir_sigmoid(tmp_f32, sig_f32)
                                        T.npuir_mul(tmp_f32, sig_f32, tmp_f32)
                                        T.npuir_mul(o_f32, tmp_f32, o_f32)

                                T.npuir_cast(o_f32, out_bf16)
                                T.copy(out_bf16, out[b, hv * _D])

        return main

    return kernel_factory()


@lru_cache(maxsize=64)
def _compile_gdn_decode_arch22(
    nk: int,
    nv: int,
    win_len: int,
    ssm_dtype: str,
    a_log_dtype: str,
    dt_bias_dtype: str,
    norm_weight_dtype: str,
    conv_bias_dtype: str,
    apply_norm: bool,
    has_conv_bias: bool,
    use_sigmoid_gate: bool,
    in_cols: int,
    scale_val: float,
    norm_eps: float,
    num_cores: int,
    device_idx: int,
) -> CachedNpuirKernel:
    return compile_npuir_kernel_isolated(
        __name__,
        "_build_gdn_decode_arch22_jit",
        dict(
            nk=nk,
            nv=nv,
            win_len=win_len,
            ssm_dtype=ssm_dtype,
            a_log_dtype=a_log_dtype,
            dt_bias_dtype=dt_bias_dtype,
            norm_weight_dtype=norm_weight_dtype,
            conv_bias_dtype=conv_bias_dtype,
            apply_norm=apply_norm,
            has_conv_bias=has_conv_bias,
            use_sigmoid_gate=use_sigmoid_gate,
            in_cols=in_cols,
            scale_val=scale_val,
            norm_eps=norm_eps,
            num_cores=num_cores,
        ),
        num_cores,
        device_idx,
    )


_DUMMY_CACHE: dict[tuple[torch.device, int], torch.Tensor] = {}


def _get_dummy(device: torch.device, size: int) -> torch.Tensor:
    key = (device, size)
    t = _DUMMY_CACHE.get(key)
    if t is None:
        t = torch.empty((size,), device=device, dtype=torch.bfloat16)
        _DUMMY_CACHE[key] = t
    return t


def fused_gdn_decode_rmsnorm_arch22(
    projected_states_qkvz: torch.Tensor,
    projected_states_ba: torch.Tensor,
    conv_weights_t: torch.Tensor,
    conv_state: torch.Tensor,
    ssm_state: torch.Tensor,
    cache_indices: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_weight: Optional[torch.Tensor],
    num_k_heads: int,
    num_v_heads: int,
    scale: Optional[float] = None,
    norm_eps: float = 1e-6,
    activation: str = "silu",
    conv_bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Single-launch 3-in-1 Fused GDN Decode + Gated RMSNorm on Ascend 910B (arch22)."""
    if not can_run_fused_gdn_decode_rmsnorm(
        projected_states_qkvz,
        projected_states_ba,
        conv_weights_t,
        conv_state,
        ssm_state,
        cache_indices,
        A_log,
        dt_bias,
        norm_weight,
        num_k_heads,
        num_v_heads,
        activation=activation,
        conv_bias=conv_bias,
    ):
        raise ValueError(
            "Inputs do not satisfy TileLang arch22 fused_gdn_decode_rmsnorm constraints"
        )

    bs = int(projected_states_qkvz.shape[0])
    nv = int(num_v_heads)
    nk = int(num_k_heads)
    if bs == 0:
        return torch.empty(
            (0, nv * _D),
            dtype=projected_states_qkvz.dtype,
            device=projected_states_qkvz.device,
        )

    dev = projected_states_qkvz.device
    qkv_dim = (2 * nk + nv) * _D
    apply_norm = norm_weight is not None
    has_conv_bias = conv_bias is not None
    use_sigmoid_gate = str(activation).lower() == "sigmoid" if apply_norm else False
    scale_val = float(_D**-0.5) if scale is None else float(scale)

    nw_arg = norm_weight if apply_norm else _get_dummy(dev, _D)
    cb_arg = conv_bias if has_conv_bias else _get_dummy(dev, qkv_dim)
    idx_i32 = (
        cache_indices
        if cache_indices.dtype == torch.int32
        else cache_indices.to(torch.int32)
    )
    out = torch.empty((bs, nv * _D), dtype=projected_states_qkvz.dtype, device=dev)

    num_cores = get_arch22_aiv_count()
    kernel = _compile_gdn_decode_arch22(
        nk,
        nv,
        int(conv_state.shape[1]),
        DTYPE_TO_TL[ssm_state.dtype],
        DTYPE_TO_TL[A_log.dtype],
        DTYPE_TO_TL[dt_bias.dtype],
        DTYPE_TO_TL[nw_arg.dtype],
        DTYPE_TO_TL[cb_arg.dtype],
        apply_norm,
        has_conv_bias,
        use_sigmoid_gate,
        int(projected_states_qkvz.shape[1]),
        scale_val,
        float(norm_eps),
        num_cores,
        int(dev.index if dev.index is not None else torch.npu.current_device()),
    )
    kernel.launch(
        projected_states_qkvz,
        projected_states_ba,
        conv_weights_t,
        conv_state,
        ssm_state,
        idx_i32,
        A_log,
        dt_bias,
        nw_arg,
        cb_arg,
        out,
    )
    return out
