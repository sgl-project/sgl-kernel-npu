# -*- coding: utf-8 -*-
# Copyright (c) 2023-2026, By Triton_Ascend & sglang_ascend

from typing import List, Optional, Tuple, Union

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from .gdn_utils import exp, prepare_chunk_indices, prepare_chunk_offsets, safe_exp


@triton.heuristics(
    {
        "USE_G": lambda args: args["g"] is not None,
        "USE_INITIAL_STATE": lambda args: args["h0"] is not None,
        "STORE_FINAL_STATE": lambda args: args["ht"] is not None,
        "SAVE_NEW_VALUE": lambda args: args["v_new"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.jit(do_not_specialize=["T"])
def chunk_gated_delta_rule_fwd_kernel_h_blockdim64_npu_kernel(
    k,
    v,
    w,
    v_new,
    g,
    h,
    h0,
    ht,
    cu_seqlens,
    chunk_offsets,
    T,
    H: tl.constexpr,
    Hg: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    USE_G: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    SAVE_NEW_VALUE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_nh = tl.program_id(1)
    i_n, i_h = i_nh // H, i_nh % H
    i_nh_64 = i_nh.to(tl.int64)
    i_n_64 = i_n.to(tl.int64)
    i_h_64 = i_h.to(tl.int64)
    T_max = 1 * T
    if IS_VARLEN:
        bos_64 = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos_64 = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = (eos_64 - bos_64).to(tl.int32)
        NT = tl.cdiv(T, BT)
        boh = tl.load(chunk_offsets + i_n).to(tl.int64)
    else:
        bos_64 = i_n_64 * T
        NT = tl.cdiv(T, BT)
        boh = i_n_64 * NT

    stride_v = H * V
    stride_h = H * K * V
    stride_k = Hg * K
    stride_w = H * K

    b_h1_bv1 = tl.zeros([128, 64], dtype=tl.float32)
    b_h1_bv2 = tl.zeros([128, 64], dtype=tl.float32)

    v_start1 = 0
    v_start2 = 64
    # A fully out-of-bounds second V tile can corrupt stores on Ascend.
    # Compile it out for V <= 64; keep both tiles for the model V=128 path.

    offs_k = tl.arange(0, 128)[:, None]
    offs_v1 = v_start1 + tl.arange(0, 64)[None, :]
    offs_v2 = v_start2 + tl.arange(0, 64)[None, :]
    mask_kv1 = (offs_k < K) & (offs_v1 < V)
    mask_kv2 = (offs_k < K) & (offs_v2 < V)

    if USE_INITIAL_STATE:
        h0_ptr = h0 + i_nh_64 * K * V
        ptr_h0_bv1 = h0_ptr + offs_k * V + offs_v1 * 1
        b_h1_bv1 += tl.load(ptr_h0_bv1, mask=mask_kv1, other=0.0).to(tl.float32)

        if V > 64:
            ptr_h0_bv2 = h0_ptr + offs_k * V + offs_v2 * 1
            b_h1_bv2 += tl.load(ptr_h0_bv2, mask=mask_kv2, other=0.0).to(tl.float32)

    # Gates are [B, H, T] after the wrapper transpose; k is [B, T, Hg, K] and
    # w/v are [B, T, H, K/V]. Packed sequences share batch zero.
    gate_bos = bos_64 if IS_VARLEN else i_n_64 * H * T_max
    g_ptr = g + gate_bos + i_h_64 * T_max
    k_base = k + (bos_64 * Hg + (i_h_64 // (H // Hg))) * K
    w_base = w + (bos_64 * H + i_h_64) * K
    v_base = v + (bos_64 * H + i_h_64) * V
    if SAVE_NEW_VALUE:
        v_new = v_new + (bos_64 * H + i_h_64) * V

    for i_t in range(NT):
        h_base = h + ((boh + i_t) * H + i_h_64) * K * V

        p_h1_bv1 = tl.make_block_ptr(
            h_base, (K, V), (V, 1), (0, v_start1), (128, 64), (1, 0)
        )
        tl.store(
            p_h1_bv1, b_h1_bv1.to(p_h1_bv1.dtype.element_ty), boundary_check=(0, 1)
        )

        if V > 64:
            p_h1_bv2 = tl.make_block_ptr(
                h_base, (K, V), (V, 1), (0, v_start2), (128, 64), (1, 0)
            )
            tl.store(
                p_h1_bv2, b_h1_bv2.to(p_h1_bv2.dtype.element_ty), boundary_check=(0, 1)
            )

        chunk_t = i_t * BT
        chunk_t_64 = i_t.to(tl.int64) * BT
        offs_t_local = tl.arange(0, BT)[:, None]
        offs_t_wv = (chunk_t + tl.arange(0, BT))[:, None]
        offs_k_wv = tl.arange(0, 128)[None, :]
        mask_w = (offs_t_wv < T) & (offs_k_wv < K)

        # Advance chunk bases in scalar int64 while keeping intra-chunk vector
        # offsets (0..BT-1) in int32 to avoid both overflow and 64-bit vector math.
        w_chunk_base = w_base + chunk_t_64 * stride_w
        ptr_w = w_chunk_base + offs_t_local * stride_w + offs_k_wv * 1
        b_w = tl.load(ptr_w, mask=mask_w, other=0.0)

        # =============load k==================

        p_k = tl.make_block_ptr(
            k_base, (K, T), (1, stride_k), (0, chunk_t), (128, BT), (0, 1)
        )
        b_k = tl.load(p_k, boundary_check=(0, 1), padding_option="zero")

        last_idx = min((i_t + 1) * BT, T) - 1
        b_g_last = tl.load(g_ptr + last_idx)

        offs_t = chunk_t + tl.arange(0, BT)
        mask_t = offs_t < T
        b_g = tl.load(g_ptr + offs_t, mask=mask_t, other=0.0)

        b_g = safe_exp(b_g_last - b_g)
        b_g_last = exp(b_g_last)

        offs_t_v = (chunk_t + tl.arange(0, BT))[:, None]
        mask_v1 = (offs_t_v < T) & (offs_v1 < V)

        v_chunk_base = v_base + chunk_t_64 * stride_v
        ptr_v1 = v_chunk_base + offs_t_local * stride_v + offs_v1 * 1
        b_v1 = tl.load(ptr_v1, mask=mask_v1, other=0.0)
        b_v_new1 = b_v1.to(tl.float32)
        b_v_new1 -= tl.dot(b_w, b_h1_bv1.to(b_w.dtype))

        if SAVE_NEW_VALUE:
            p_v_new1 = tl.make_block_ptr(
                v_new,
                (T, V),
                (stride_v, 1),
                (chunk_t, v_start1),
                (BT, 64),
                (1, 0),
            )
            tl.store(
                p_v_new1, b_v_new1.to(p_v_new1.dtype.element_ty), boundary_check=(0, 1)
            )

        if USE_G:
            b_v_new1 = b_v_new1 * b_g[:, None]
            b_h1_bv1 = b_h1_bv1 * b_g_last

        b_v_new1 = b_v_new1.to(k.dtype.element_ty)
        b_h1_bv1 += tl.dot(b_k, b_v_new1)

        if V > 64:
            mask_v2 = (offs_t_v < T) & (offs_v2 < V)
            ptr_v2 = v_chunk_base + offs_t_local * stride_v + offs_v2 * 1
            b_v2 = tl.load(ptr_v2, mask=mask_v2, other=0.0)
            b_v_new2 = b_v2.to(tl.float32)
            b_v_new2 -= tl.dot(b_w, b_h1_bv2.to(b_w.dtype))

            if SAVE_NEW_VALUE:
                p_v_new2 = tl.make_block_ptr(
                    v_new,
                    (T, V),
                    (stride_v, 1),
                    (chunk_t, v_start2),
                    (BT, 64),
                    (1, 0),
                )
                tl.store(
                    p_v_new2,
                    b_v_new2.to(p_v_new2.dtype.element_ty),
                    boundary_check=(0, 1),
                )

            if USE_G:
                b_v_new2 = b_v_new2 * b_g[:, None]
                b_h1_bv2 = b_h1_bv2 * b_g_last

            b_v_new2 = b_v_new2.to(k.dtype.element_ty)
            b_h1_bv2 += tl.dot(b_k, b_v_new2)

    if STORE_FINAL_STATE:
        ht_ptr = ht + i_nh_64 * K * V
        p_ht1_bv1 = tl.make_block_ptr(
            ht_ptr, (K, V), (V, 1), (0, v_start1), (128, 64), (1, 0)
        )
        tl.store(
            p_ht1_bv1, b_h1_bv1.to(p_ht1_bv1.dtype.element_ty), boundary_check=(0, 1)
        )

        if V > 64:
            p_ht1_bv2 = tl.make_block_ptr(
                ht_ptr, (K, V), (V, 1), (0, v_start2), (128, 64), (1, 0)
            )
            tl.store(
                p_ht1_bv2,
                b_h1_bv2.to(p_ht1_bv2.dtype.element_ty),
                boundary_check=(0, 1),
            )


def chunk_gated_delta_rule_fwd_h_npu(
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    g: Optional[torch.Tensor] = None,
    initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = False,
    chunk_size: int = 64,  # SY: remove this argument and force chunk size 64?
    save_new_value: bool = True,
    cu_seqlens: Optional[torch.LongTensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    B, T, Hg, K, V = *k.shape, u.shape[-1]
    H = u.shape[-2]
    BT = chunk_size

    chunk_indices = (
        prepare_chunk_indices(cu_seqlens, chunk_size)
        if cu_seqlens is not None
        else None
    )
    # N: the actual number of sequences in the batch with either equal or variable lengths
    if cu_seqlens is None:
        N, NT, chunk_offsets = B, triton.cdiv(T, BT), None
    else:
        N, NT, chunk_offsets = (
            len(cu_seqlens) - 1,
            len(chunk_indices),
            prepare_chunk_offsets(cu_seqlens, BT),
        )
    assert K <= 256, "current kernel does not support head dimension larger than 256."
    h = k.new_empty(B, NT, H, K, V)
    final_state = (
        k.new_empty(N, H, K, V, dtype=torch.float32) if output_final_state else None
    )

    v_new = torch.empty_like(u) if save_new_value else None
    # Pre-transpose tensors outside the kernel to ensure contiguous memory access within the kernel
    # avoiding scattered (non-contiguous) access that may lead to axis expansion
    g = g.transpose(1, 2).contiguous()

    def grid(meta):
        return (1, N * H)

    chunk_gated_delta_rule_fwd_kernel_h_blockdim64_npu_kernel[grid](
        k=k,
        v=u,
        w=w,
        v_new=v_new,
        g=g,
        h=h,
        h0=initial_state,
        ht=final_state,
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets,
        T=T,
        H=H,
        Hg=Hg,
        K=K,
        V=V,
        BT=BT,
        num_warps=4,
        num_stages=2,
    )
    return h, v_new, final_state
