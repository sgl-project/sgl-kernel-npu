"""TileLang-MLIR-Ascend (target="npuir") Fused GDN Prefill (+ optional Gated RMSNorm & Radix Checkpoint) for Ascend 910B (arch22)."""

from functools import lru_cache
from typing import Optional

import torch

from .....operators.attention.gdn.fused_gdn_prefill import can_run_fused_gdn_prefill
from ._npuir_common import (
    DTYPE_TO_TL,
    CachedNpuirKernel,
    compile_npuir_kernel_isolated,
    get_arch22_aiv_count,
)

_D = 128
_BT = 64
_TILE_V = 32
_NUM_TILES_V = _D // _TILE_V


def _build_gdn_prefill_arch22_jit(
    nk: int,
    nv: int,
    a_dtype: str,
    b_dtype: str,
    a_log_dtype: str,
    dt_bias_dtype: str,
    ssm_dtype: str,
    norm_weight_dtype: str,
    in_cols: int,
    z_cols: int,
    z_offset: int,
    save_ckpt: bool,
    apply_norm: bool,
    use_sigmoid_gate: bool,
    norm_eps: float,
    num_cores: int,
):
    import tilelang
    import tilelang.language as T

    g_ratio = nv // nk
    scale_val = float(_D**-0.5)
    inv_d = 1.0 / float(_D)

    @tilelang.jit(target="npuir")
    def kernel_factory():
        T_len = T.symbolic("T_len")
        num_slots = T.symbolic("num_slots")
        B_len = T.symbolic("B_len")
        cu_len = T.symbolic("cu_len")
        z_rows = T.symbolic("z_rows")

        @T.prim_func
        def main(
            mixed_qkv: T.Tensor[(T_len, in_cols), "bfloat16"],
            a: T.Tensor[(T_len, nv), a_dtype],
            b: T.Tensor[(T_len, nv), b_dtype],
            A_log: T.Tensor[(nv,), a_log_dtype],
            dt_bias: T.Tensor[(nv,), dt_bias_dtype],
            ssm_states: T.Tensor[(num_slots, nv, _D, _D), ssm_dtype],
            cache_indices: T.Tensor[(B_len,), "int32"],
            cu_seqlens: T.Tensor[(cu_len,), "int32"],
            ckpt_chunk_idx: T.Tensor[(B_len,), "int32"],
            ckpt_dst_slots: T.Tensor[(B_len,), "int32"],
            norm_weight: T.Tensor[(_D,), norm_weight_dtype],
            z_source: T.Tensor[(z_rows, z_cols), "bfloat16"],
            o_f32_gm: T.Tensor[(T_len, nv, _D), "float32"],
            out: T.Tensor[(T_len, nv, _D), "bfloat16"],
        ):
            with T.Kernel(num_cores, is_npu=True) as (cid, _):
                x_bf16 = T.alloc_ub((1, _D), "bfloat16")
                nw_bf16 = T.alloc_ub((1, _D), "bfloat16")
                nw_f32 = T.alloc_ub((1, _D), "float32")
                q_f32 = T.alloc_ub((1, _D), "float32")
                k_f32 = T.alloc_ub((1, _D), "float32")
                v_f32 = T.alloc_ub((1, _D), "float32")
                tmp_f32 = T.alloc_ub((1, _D), "float32")
                sig_f32 = T.alloc_ub((1, _D), "float32")
                o_row_f32 = T.alloc_ub((1, _D), "float32")
                out_bf16 = T.alloc_ub((1, _D), "bfloat16")
                o_tile_row_f32 = T.alloc_ub((1, _TILE_V), "float32")
                o_tile_row_bf16 = T.alloc_ub((1, _TILE_V), "bfloat16")

                ss_1 = T.alloc_ub((1, 1), "float32")
                sc_1 = T.alloc_ub((1, 1), "float32")

                s_f32 = T.alloc_ub((_TILE_V, _D), "float32")
                tmp_2d = T.alloc_ub((_TILE_V, _D), "float32")
                vec_brc = T.alloc_ub((_TILE_V, _D), "float32")
                s_bf16 = T.alloc_ub((_TILE_V, _D), "bfloat16")
                v_tile = T.alloc_ub((_TILE_V, 1), "float32")
                vhat_tile = T.alloc_ub((_TILE_V, 1), "float32")
                o_tile = T.alloc_ub((_TILE_V, 1), "float32")

                if apply_norm:
                    if norm_weight_dtype == "bfloat16":
                        T.copy(norm_weight[0], nw_bf16)
                        T.npuir_cast(nw_bf16, nw_f32)
                    else:
                        T.copy(norm_weight[0], nw_f32)

                total_tasks = B_len * nv
                num_iters = (total_tasks + num_cores - 1) // num_cores
                for it in T.serial(num_iters):
                    tid = cid + it * num_cores
                    if tid < total_tasks:
                        bi = tid // nv
                        hv = tid % nv
                        hk = hv // g_ratio

                        slot = cache_indices[bi]
                        bos = cu_seqlens[bi]
                        eos = cu_seqlens[bi + 1]
                        seq_len = eos - bos

                        if (slot >= 0) and (seq_len > 0):
                            alog_val = T.cast(A_log[hv], "float32")
                            dt_val = T.cast(dt_bias[hv], "float32")
                            sc_1[0, 0] = alog_val
                            T.npuir_exp(sc_1, sc_1)
                            neg_exp_a = -sc_1[0, 0]

                            ci_val = ckpt_chunk_idx[bi]
                            cd_val = ckpt_dst_slots[bi]
                            ckpt_tok = ci_val * _BT

                            q_col = hk * _D
                            k_col = (nk + hk) * _D
                            v_col = (2 * nk + hv) * _D

                            for tv in T.serial(_NUM_TILES_V):
                                row0 = tv * _TILE_V
                                if ssm_dtype == "bfloat16":
                                    T.copy(ssm_states[slot, hv, row0, 0], s_bf16)
                                    T.npuir_cast(s_bf16, s_f32)
                                else:
                                    T.copy(ssm_states[slot, hv, row0, 0], s_f32)

                                for local_t in T.serial(seq_len):
                                    if save_ckpt:
                                        if (
                                            (ci_val >= 0)
                                            and (cd_val >= 0)
                                            and (local_t == ckpt_tok)
                                        ):
                                            if ssm_dtype == "bfloat16":
                                                T.npuir_cast(s_f32, s_bf16)
                                                T.copy(
                                                    s_bf16,
                                                    ssm_states[cd_val, hv, row0, 0],
                                                )
                                            else:
                                                T.copy(
                                                    s_f32,
                                                    ssm_states[cd_val, hv, row0, 0],
                                                )

                                    t = bos + local_t

                                    # Q L2Norm * scale
                                    T.copy(mixed_qkv[t, q_col], x_bf16)
                                    T.npuir_cast(x_bf16, q_f32)
                                    T.npuir_mul(q_f32, q_f32, tmp_f32)
                                    T.reduce_sum(tmp_f32, ss_1, dim=1)
                                    T.npuir_add(ss_1, 1e-12, ss_1)
                                    T.npuir_rsqrt(ss_1, ss_1)
                                    T.npuir_mul(ss_1, scale_val, ss_1)
                                    T.npuir_brc(ss_1, tmp_f32)
                                    T.npuir_mul(q_f32, tmp_f32, q_f32)

                                    # K L2Norm
                                    T.copy(mixed_qkv[t, k_col], x_bf16)
                                    T.npuir_cast(x_bf16, k_f32)
                                    T.npuir_mul(k_f32, k_f32, tmp_f32)
                                    T.reduce_sum(tmp_f32, ss_1, dim=1)
                                    T.npuir_add(ss_1, 1e-12, ss_1)
                                    T.npuir_rsqrt(ss_1, ss_1)
                                    T.npuir_brc(ss_1, tmp_f32)
                                    T.npuir_mul(k_f32, tmp_f32, k_f32)

                                    # V
                                    T.copy(mixed_qkv[t, v_col], x_bf16)
                                    T.npuir_cast(x_bf16, v_f32)

                                    # Gating
                                    a_val = T.cast(a[t, hv], "float32")
                                    b_val = T.cast(b[t, hv], "float32")
                                    sp_in = a_val + dt_val
                                    if sp_in > 20.0:
                                        sc_1[0, 0] = sp_in
                                    else:
                                        sc_1[0, 0] = sp_in
                                        T.npuir_exp(sc_1, sc_1)
                                        T.npuir_add(sc_1, 1.0, sc_1)
                                        T.npuir_ln(sc_1, sc_1)
                                    sc_1[0, 0] = neg_exp_a * sc_1[0, 0]
                                    T.npuir_exp(sc_1, sc_1)
                                    decay_val = sc_1[0, 0]

                                    sc_1[0, 0] = -b_val
                                    T.npuir_exp(sc_1, sc_1)
                                    beta_val = 1.0 / (1.0 + sc_1[0, 0])

                                    # Delta rule update
                                    T.npuir_mul(s_f32, decay_val, s_f32)
                                    T.npuir_brc(k_f32, vec_brc)
                                    T.npuir_mul(s_f32, vec_brc, tmp_2d)
                                    T.reduce_sum(tmp_2d, vhat_tile, dim=1)

                                    T.copy(v_f32[0, row0 : row0 + _TILE_V], v_tile)
                                    T.npuir_sub(v_tile, vhat_tile, v_tile)
                                    T.npuir_mul(v_tile, beta_val, v_tile)
                                    T.npuir_brc(v_tile, tmp_2d)
                                    T.npuir_mul(tmp_2d, vec_brc, tmp_2d)
                                    T.npuir_add(s_f32, tmp_2d, s_f32)

                                    T.npuir_brc(q_f32, vec_brc)
                                    T.npuir_mul(s_f32, vec_brc, tmp_2d)
                                    T.reduce_sum(tmp_2d, o_tile, dim=1)

                                    T.copy(o_tile, o_tile_row_f32)
                                    if apply_norm:
                                        T.copy(o_tile_row_f32, o_f32_gm[t, hv, row0])
                                    else:
                                        T.npuir_cast(o_tile_row_f32, o_tile_row_bf16)
                                        T.copy(o_tile_row_bf16, out[t, hv, row0])

                                # Store final SSM state
                                if ssm_dtype == "bfloat16":
                                    T.npuir_cast(s_f32, s_bf16)
                                    T.copy(s_bf16, ssm_states[slot, hv, row0, 0])
                                else:
                                    T.copy(s_f32, ssm_states[slot, hv, row0, 0])

                            # Optional Gated RMSNorm pass over seq_len
                            if apply_norm:
                                z_col = z_offset + hv * _D
                                for local_t in T.serial(seq_len):
                                    t = bos + local_t
                                    T.copy(o_f32_gm[t, hv, 0], o_row_f32)
                                    T.npuir_mul(o_row_f32, o_row_f32, tmp_f32)
                                    T.reduce_sum(tmp_f32, ss_1, dim=1)
                                    T.npuir_mul(ss_1, inv_d, ss_1)
                                    T.npuir_add(ss_1, norm_eps, ss_1)
                                    T.npuir_rsqrt(ss_1, ss_1)
                                    T.npuir_brc(ss_1, tmp_f32)
                                    T.npuir_mul(o_row_f32, tmp_f32, o_row_f32)
                                    T.npuir_mul(o_row_f32, nw_f32, o_row_f32)

                                    T.copy(z_source[t, z_col], x_bf16)
                                    T.npuir_cast(x_bf16, tmp_f32)
                                    if use_sigmoid_gate:
                                        T.npuir_sigmoid(tmp_f32, sig_f32)
                                        T.npuir_mul(o_row_f32, sig_f32, o_row_f32)
                                    else:
                                        T.npuir_sigmoid(tmp_f32, sig_f32)
                                        T.npuir_mul(tmp_f32, sig_f32, tmp_f32)
                                        T.npuir_mul(o_row_f32, tmp_f32, o_row_f32)

                                    T.npuir_cast(o_row_f32, out_bf16)
                                    T.copy(out_bf16, out[t, hv, 0])

        return main

    return kernel_factory()


@lru_cache(maxsize=64)
def _compile_gdn_prefill_arch22(
    nk: int,
    nv: int,
    a_dtype: str,
    b_dtype: str,
    a_log_dtype: str,
    dt_bias_dtype: str,
    ssm_dtype: str,
    norm_weight_dtype: str,
    in_cols: int,
    z_cols: int,
    z_offset: int,
    save_ckpt: bool,
    apply_norm: bool,
    use_sigmoid_gate: bool,
    norm_eps: float,
    num_cores: int,
    device_idx: int,
) -> CachedNpuirKernel:
    return compile_npuir_kernel_isolated(
        __name__,
        "_build_gdn_prefill_arch22_jit",
        dict(
            nk=nk,
            nv=nv,
            a_dtype=a_dtype,
            b_dtype=b_dtype,
            a_log_dtype=a_log_dtype,
            dt_bias_dtype=dt_bias_dtype,
            ssm_dtype=ssm_dtype,
            norm_weight_dtype=norm_weight_dtype,
            in_cols=in_cols,
            z_cols=z_cols,
            z_offset=z_offset,
            save_ckpt=save_ckpt,
            apply_norm=apply_norm,
            use_sigmoid_gate=use_sigmoid_gate,
            norm_eps=norm_eps,
            num_cores=num_cores,
        ),
        num_cores,
        device_idx,
    )


_DUMMY_CACHE: dict[tuple[torch.device, tuple[int, ...], torch.dtype], torch.Tensor] = {}


def _get_dummy(
    device: torch.device, shape: tuple[int, ...], dtype: torch.dtype
) -> torch.Tensor:
    key = (device, shape, dtype)
    t = _DUMMY_CACHE.get(key)
    if t is None:
        t = torch.zeros(shape, device=device, dtype=dtype)
        _DUMMY_CACHE[key] = t
    return t


def fused_gdn_prefill_arch22(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    chunk_indices: Optional[torch.Tensor],
    chunk_offsets: Optional[torch.Tensor],
    num_k_heads: int,
    num_v_heads: int,
    total_valid_tokens: Optional[int] = None,
    ckpt_chunk_idx: Optional[torch.Tensor] = None,
    ckpt_dst_slots: Optional[torch.Tensor] = None,
    norm_weight: Optional[torch.Tensor] = None,
    norm_eps: float = 1e-6,
    activation: str = "silu",
    z_source: Optional[torch.Tensor] = None,
    z_offset: int = 0,
) -> torch.Tensor:
    """Fused GDN Prefill (+ optional Gated RMSNorm & Radix Checkpoint) on Ascend 910B (arch22)."""
    if not can_run_fused_gdn_prefill(
        mixed_qkv,
        a,
        b,
        A_log,
        dt_bias,
        ssm_states,
        cache_indices,
        cu_seqlens,
        num_k_heads,
        num_v_heads,
        norm_weight=norm_weight,
        activation=activation,
        z_source=z_source,
        z_offset=z_offset,
    ):
        raise ValueError(
            "Inputs do not satisfy TileLang arch22 fused_gdn_prefill constraints"
        )

    nk = int(num_k_heads)
    nv = int(num_v_heads)
    T_len = int(mixed_qkv.shape[0])
    B_len = int(cu_seqlens.shape[0]) - 1
    dev = mixed_qkv.device

    if total_valid_tokens is None:
        total_valid_tokens = int(cu_seqlens[-1].item()) if B_len > 0 else 0
    if T_len == 0 or B_len <= 0 or total_valid_tokens <= 0:
        return torch.zeros((T_len, nv, _D), dtype=mixed_qkv.dtype, device=dev)
    if chunk_indices is not None and chunk_indices.shape[0] == 0:
        return torch.zeros((T_len, nv, _D), dtype=mixed_qkv.dtype, device=dev)

    qkv_dim = (2 * nk + nv) * _D
    apply_norm = norm_weight is not None
    save_ckpt = ckpt_chunk_idx is not None and ckpt_dst_slots is not None
    use_sigmoid_gate = str(activation).lower() == "sigmoid" if apply_norm else False

    z_src = z_source if (apply_norm and z_source is not None) else mixed_qkv
    z_off = (
        int(z_offset)
        if (apply_norm and z_source is not None)
        else (qkv_dim if apply_norm else 0)
    )

    nw_arg = norm_weight if apply_norm else _get_dummy(dev, (_D,), torch.bfloat16)
    ckpt_ci_arg = (
        ckpt_chunk_idx.to(torch.int32)
        if save_ckpt and ckpt_chunk_idx.dtype != torch.int32
        else (
            ckpt_chunk_idx
            if save_ckpt
            else torch.full((B_len,), -1, dtype=torch.int32, device=dev)
        )
    )
    ckpt_dst_arg = (
        ckpt_dst_slots.to(torch.int32)
        if save_ckpt and ckpt_dst_slots.dtype != torch.int32
        else (
            ckpt_dst_slots
            if save_ckpt
            else torch.full((B_len,), -1, dtype=torch.int32, device=dev)
        )
    )

    out = torch.zeros((T_len, nv, _D), dtype=mixed_qkv.dtype, device=dev)
    o_f32_gm = (
        torch.empty((T_len, nv, _D), dtype=torch.float32, device=dev)
        if apply_norm
        else _get_dummy(dev, (1, nv, _D), torch.float32)
    )

    num_cores = get_arch22_aiv_count()
    device_idx = int(dev.index if dev.index is not None else torch.npu.current_device())
    kernel = _compile_gdn_prefill_arch22(
        nk,
        nv,
        DTYPE_TO_TL[a.dtype],
        DTYPE_TO_TL[b.dtype],
        DTYPE_TO_TL[A_log.dtype],
        DTYPE_TO_TL[dt_bias.dtype],
        DTYPE_TO_TL[ssm_states.dtype],
        DTYPE_TO_TL[nw_arg.dtype],
        int(mixed_qkv.shape[1]),
        int(z_src.shape[1]),
        z_off,
        save_ckpt,
        apply_norm,
        use_sigmoid_gate,
        float(norm_eps),
        num_cores,
        device_idx,
    )
    kernel.launch(
        mixed_qkv,
        a,
        b,
        A_log,
        dt_bias,
        ssm_states,
        cache_indices[:B_len],
        cu_seqlens,
        ckpt_ci_arg[:B_len],
        ckpt_dst_arg[:B_len],
        nw_arg,
        z_src,
        o_f32_gm,
        out,
    )
    return out
