"""Fused QSA indexer preparation & logical-to-physical slot mapping kernels (Triton/AIV).

Three graph-capturable, shape-general kernels replacing ~60+ unfused PyTorch ops
per QSA layer on Ascend NPU:
1. ``qsa_index_q_norm_rope_store``: fused Q split + GemmaRMSNorm + (M)RoPE +
   raw-K pending-ring store + RoPE-position store.
2. ``qsa_index_k_compress_store``: fused pending-ring gather + FP32 group mean +
   GemmaRMSNorm + (M)RoPE + compressed-K store.
3. ``qsa_logical_to_physical``: fused bounds-checked logical->physical slot gather
   supporting both graph-mode ``req_to_token`` and eager ``token_slot_table``.
"""

from functools import lru_cache
from typing import Optional

import torch
import triton
import triton.language as tl

from ._common import is_arch22 as _is_arch22

__all__ = [
    "qsa_index_q_norm_rope_store",
    "qsa_index_k_compress_store",
    "qsa_logical_to_physical",
]


@lru_cache(maxsize=None)
def _vector_cores(device_index: int) -> int:
    props = triton.runtime.driver.active.utils.get_device_properties(device_index)
    cores = int(props.get("num_vectorcore") or 0)
    if cores <= 0:
        cores = int(props.get("num_aicore") or 0) * 2
    if cores <= 0:
        raise RuntimeError("Invalid NPU vector-core count")
    return cores


_TRITON_VER = tuple(int(x) for x in triton.__version__.split(".")[:2] if x.isdigit())


@triton.jit(
    do_not_specialize=[
        "NUM_TOKENS",
        "POS_STRIDE",
        "QK_STRIDE_R",
        "K_BUF_STRIDE_R",
        "COS_SIN_STRIDE_R",
        "HEAD_DIM_RT",
        "EPS",
        "PROGRAMS",
    ]
)
def _qsa_index_q_prep_kernel(
    QK_ptr,
    Q_out_ptr,
    Weight_ptr,
    CosSin_ptr,
    AxisMap_ptr,
    Pos_ptr,
    CacheLoc_ptr,
    KeyBuf_ptr,
    RopeBuf_ptr,
    NUM_TOKENS,
    POS_STRIDE,
    QK_STRIDE_R,
    K_BUF_STRIDE_R,
    COS_SIN_STRIDE_R,
    HEAD_DIM_RT,
    EPS,
    PROGRAMS,
    NUM_AXES: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    Q_HEADS_PADDED: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HEAD_PAD: tl.constexpr,
    ROTARY_DIM: tl.constexpr,
    HALF: tl.constexpr,
    HALF_PAD: tl.constexpr,
    TAIL: tl.constexpr,
    TAIL_PAD: tl.constexpr,
    IS_NEOX: tl.constexpr,
    USE_RT_HEAD_DIM: tl.constexpr,
):
    pid = tl.program_id(0)
    r_offs = tl.arange(0, HALF_PAD)
    r_mask = r_offs < HALF
    if IS_NEOX:
        off0 = r_offs
        off1 = HALF + r_offs
    else:
        off0 = 2 * r_offs
        off1 = 2 * r_offs + 1
    if USE_RT_HEAD_DIM:
        d_offs = tl.arange(0, HEAD_PAD)
        d_mask = d_offs < HEAD_DIM

    w0 = tl.load(Weight_ptr + off0, mask=r_mask, other=0.0).to(tl.float32) + 1.0
    w1 = tl.load(Weight_ptr + off1, mask=r_mask, other=0.0).to(tl.float32) + 1.0
    if TAIL > 0:
        t_offs = tl.arange(0, TAIL_PAD)
        t_mask = t_offs < TAIL
        off_t = ROTARY_DIM + t_offs
        wt = tl.load(Weight_ptr + off_t, mask=t_mask, other=0.0).to(tl.float32) + 1.0

    ax = tl.load(AxisMap_ptr + r_offs, mask=r_mask, other=0)
    inv_d = 1.0 / HEAD_DIM

    for tok in range(pid, NUM_TOKENS, PROGRAMS):
        tok64 = tok.to(tl.int64)
        loc = tl.load(CacheLoc_ptr + tok64).to(tl.int64)

        pos0 = tl.load(Pos_ptr + tok64).to(tl.int64)
        if NUM_AXES > 1:
            pos1 = tl.load(Pos_ptr + POS_STRIDE + tok64).to(tl.int64)
        else:
            pos1 = pos0
        if NUM_AXES > 2:
            pos2 = tl.load(Pos_ptr + 2 * POS_STRIDE + tok64).to(tl.int64)
        else:
            pos2 = pos0

        # Store 3-axis RoPE coordinates for pending-group compression.
        rope_ty = RopeBuf_ptr.dtype.element_ty
        tl.store(RopeBuf_ptr + loc * 3 + 0, pos0.to(rope_ty))
        tl.store(RopeBuf_ptr + loc * 3 + 1, pos1.to(rope_ty))
        tl.store(RopeBuf_ptr + loc * 3 + 2, pos2.to(rope_ty))

        # Store raw token K into key_state_buffer[loc, :].
        k_dst = KeyBuf_ptr + loc * K_BUF_STRIDE_R
        if USE_RT_HEAD_DIM:
            # Triton < 3.3 (arch22): contiguous K copy + runtime HEAD_DIM_RT avoids
            # InterleaveOptimization.cpp folding h * HEAD_DIM into off1 (+1).
            k_src = QK_ptr + tok64 * QK_STRIDE_R + NUM_Q_HEADS * HEAD_DIM_RT
            k_vec = tl.load(k_src + d_offs, mask=d_mask, other=0.0)
            tl.store(k_dst + d_offs, k_vec, mask=d_mask)
            compute_ty = k_vec.dtype
        else:
            k_src = QK_ptr + tok64 * QK_STRIDE_R + NUM_Q_HEADS * HEAD_DIM
            k0 = tl.load(k_src + off0, mask=r_mask, other=0.0)
            k1 = tl.load(k_src + off1, mask=r_mask, other=0.0)
            tl.store(k_dst + off0, k0, mask=r_mask)
            tl.store(k_dst + off1, k1, mask=r_mask)
            if TAIL > 0:
                kt = tl.load(k_src + off_t, mask=t_mask, other=0.0)
                tl.store(k_dst + off_t, kt, mask=t_mask)
            compute_ty = k0.dtype

        # Gather cos/sin via contiguous 1D loads per axis (avoids indirect-stride
        # MLIR errors on Triton 3.2 / arch22 while remaining identical on arch35).
        c_raw = tl.load(
            CosSin_ptr + pos0 * COS_SIN_STRIDE_R + r_offs, mask=r_mask, other=1.0
        )
        s_raw = tl.load(
            CosSin_ptr + pos0 * COS_SIN_STRIDE_R + HALF + r_offs, mask=r_mask, other=0.0
        )
        if NUM_AXES > 1:
            c1 = tl.load(
                CosSin_ptr + pos1 * COS_SIN_STRIDE_R + r_offs, mask=r_mask, other=1.0
            )
            s1 = tl.load(
                CosSin_ptr + pos1 * COS_SIN_STRIDE_R + HALF + r_offs,
                mask=r_mask,
                other=0.0,
            )
            c_raw = tl.where(ax == 1, c1, c_raw)
            s_raw = tl.where(ax == 1, s1, s_raw)
        if NUM_AXES > 2:
            c2 = tl.load(
                CosSin_ptr + pos2 * COS_SIN_STRIDE_R + r_offs, mask=r_mask, other=1.0
            )
            s2 = tl.load(
                CosSin_ptr + pos2 * COS_SIN_STRIDE_R + HALF + r_offs,
                mask=r_mask,
                other=0.0,
            )
            c_raw = tl.where(ax == 2, c2, c_raw)
            s_raw = tl.where(ax == 2, s2, s_raw)
        c = c_raw.to(compute_ty).to(tl.float32)
        s = s_raw.to(compute_ty).to(tl.float32)

        for h in range(NUM_Q_HEADS):
            if USE_RT_HEAD_DIM:
                q_src = QK_ptr + tok64 * QK_STRIDE_R + h * HEAD_DIM_RT
                q_dst = Q_out_ptr + (tok64 * Q_HEADS_PADDED + h) * HEAD_DIM_RT
            else:
                q_src = QK_ptr + tok64 * QK_STRIDE_R + h * HEAD_DIM
                q_dst = Q_out_ptr + (tok64 * Q_HEADS_PADDED + h) * HEAD_DIM
            x0 = tl.load(q_src + off0, mask=r_mask, other=0.0).to(tl.float32)
            x1 = tl.load(q_src + off1, mask=r_mask, other=0.0).to(tl.float32)
            ss = tl.sum(x0 * x0, axis=0) + tl.sum(x1 * x1, axis=0)
            if TAIL > 0:
                xt = tl.load(q_src + off_t, mask=t_mask, other=0.0).to(tl.float32)
                ss = ss + tl.sum(xt * xt, axis=0)
            inv_rms = 1.0 / tl.sqrt(ss * inv_d + EPS)
            y0 = (x0 * inv_rms * w0).to(compute_ty).to(tl.float32)
            y1 = (x1 * inv_rms * w1).to(compute_ty).to(tl.float32)
            o0 = (
                (y0 * c).to(compute_ty).to(tl.float32)
                - (y1 * s).to(compute_ty).to(tl.float32)
            ).to(compute_ty)
            o1 = (
                (y1 * c).to(compute_ty).to(tl.float32)
                + (y0 * s).to(compute_ty).to(tl.float32)
            ).to(compute_ty)
            tl.store(q_dst + off0, o0.to(Q_out_ptr.dtype.element_ty), mask=r_mask)
            tl.store(q_dst + off1, o1.to(Q_out_ptr.dtype.element_ty), mask=r_mask)
            if TAIL > 0:
                ot = (xt * inv_rms * wt).to(compute_ty)
                tl.store(q_dst + off_t, ot.to(Q_out_ptr.dtype.element_ty), mask=t_mask)

        for h in range(NUM_Q_HEADS, Q_HEADS_PADDED):
            if USE_RT_HEAD_DIM:
                q_dst = Q_out_ptr + (tok64 * Q_HEADS_PADDED + h) * HEAD_DIM_RT
                z_d = tl.zeros([HEAD_PAD], dtype=Q_out_ptr.dtype.element_ty)
                tl.store(q_dst + d_offs, z_d, mask=d_mask)
            else:
                q_dst = Q_out_ptr + (tok64 * Q_HEADS_PADDED + h) * HEAD_DIM
                z_r = tl.zeros([HALF_PAD], dtype=Q_out_ptr.dtype.element_ty)
                tl.store(q_dst + off0, z_r, mask=r_mask)
                tl.store(q_dst + off1, z_r, mask=r_mask)
                if TAIL > 0:
                    z_t = tl.zeros([TAIL_PAD], dtype=Q_out_ptr.dtype.element_ty)
                    tl.store(q_dst + off_t, z_t, mask=t_mask)


@triton.jit(
    do_not_specialize=[
        "NUM_GROUPS",
        "K_BUF_STRIDE_R",
        "COMP_STRIDE_R",
        "COS_SIN_STRIDE_R",
        "EPS",
        "PROGRAMS",
    ]
)
def _qsa_index_k_compress_kernel(
    KeyBuf_ptr,
    GroupLocs_ptr,
    RopeBuf_ptr,
    CosSin_ptr,
    AxisMap_ptr,
    Weight_ptr,
    WriteLocs_ptr,
    CompBuf_ptr,
    NUM_GROUPS,
    K_BUF_STRIDE_R,
    COMP_STRIDE_R,
    COS_SIN_STRIDE_R,
    EPS,
    PROGRAMS,
    COMPRESS_RATIO: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROTARY_DIM: tl.constexpr,
    HALF: tl.constexpr,
    HALF_PAD: tl.constexpr,
    TAIL: tl.constexpr,
    TAIL_PAD: tl.constexpr,
    IS_NEOX: tl.constexpr,
):
    pid = tl.program_id(0)
    r_offs = tl.arange(0, HALF_PAD)
    r_mask = r_offs < HALF
    if IS_NEOX:
        off0 = r_offs
        off1 = HALF + r_offs
    else:
        off0 = 2 * r_offs
        off1 = 2 * r_offs + 1

    w0 = tl.load(Weight_ptr + off0, mask=r_mask, other=0.0).to(tl.float32) + 1.0
    w1 = tl.load(Weight_ptr + off1, mask=r_mask, other=0.0).to(tl.float32) + 1.0
    if TAIL > 0:
        t_offs = tl.arange(0, TAIL_PAD)
        t_mask = t_offs < TAIL
        off_t = ROTARY_DIM + t_offs
        wt = tl.load(Weight_ptr + off_t, mask=t_mask, other=0.0).to(tl.float32) + 1.0

    ax = tl.load(AxisMap_ptr + r_offs, mask=r_mask, other=0)
    inv_r = 1.0 / COMPRESS_RATIO
    inv_d = 1.0 / HEAD_DIM
    compute_dtype = KeyBuf_ptr.dtype.element_ty

    for g in range(pid, NUM_GROUPS, PROGRAMS):
        g64 = g.to(tl.int64)
        loc0 = tl.load(GroupLocs_ptr + g64 * COMPRESS_RATIO).to(tl.int64)

        # FP32 mean over COMPRESS_RATIO members, then round to storage dtype.
        acc0 = tl.load(
            KeyBuf_ptr + loc0 * K_BUF_STRIDE_R + off0, mask=r_mask, other=0.0
        ).to(tl.float32)
        acc1 = tl.load(
            KeyBuf_ptr + loc0 * K_BUF_STRIDE_R + off1, mask=r_mask, other=0.0
        ).to(tl.float32)
        if TAIL > 0:
            acc_t = tl.load(
                KeyBuf_ptr + loc0 * K_BUF_STRIDE_R + off_t, mask=t_mask, other=0.0
            ).to(tl.float32)

        for r in range(1, COMPRESS_RATIO):
            loc_r = tl.load(GroupLocs_ptr + g64 * COMPRESS_RATIO + r).to(tl.int64)
            acc0 += tl.load(
                KeyBuf_ptr + loc_r * K_BUF_STRIDE_R + off0, mask=r_mask, other=0.0
            ).to(tl.float32)
            acc1 += tl.load(
                KeyBuf_ptr + loc_r * K_BUF_STRIDE_R + off1, mask=r_mask, other=0.0
            ).to(tl.float32)
            if TAIL > 0:
                acc_t += tl.load(
                    KeyBuf_ptr + loc_r * K_BUF_STRIDE_R + off_t, mask=t_mask, other=0.0
                ).to(tl.float32)

        m0 = (acc0 * inv_r).to(compute_dtype).to(tl.float32)
        m1 = (acc1 * inv_r).to(compute_dtype).to(tl.float32)
        ss = tl.sum(m0 * m0, axis=0) + tl.sum(m1 * m1, axis=0)
        if TAIL > 0:
            mt = (acc_t * inv_r).to(compute_dtype).to(tl.float32)
            ss = ss + tl.sum(mt * mt, axis=0)
        inv_rms = 1.0 / tl.sqrt(ss * inv_d + EPS)

        y0 = (m0 * inv_rms * w0).to(compute_dtype).to(tl.float32)
        y1 = (m1 * inv_rms * w1).to(compute_dtype).to(tl.float32)

        pos0 = tl.load(RopeBuf_ptr + loc0 * 3 + 0).to(tl.int64)
        pos1 = tl.load(RopeBuf_ptr + loc0 * 3 + 1).to(tl.int64)
        pos2 = tl.load(RopeBuf_ptr + loc0 * 3 + 2).to(tl.int64)
        p = tl.where(ax == 0, pos0, tl.where(ax == 1, pos1, pos2))
        c = (
            tl.load(CosSin_ptr + p * COS_SIN_STRIDE_R + r_offs, mask=r_mask, other=1.0)
            .to(compute_dtype)
            .to(tl.float32)
        )
        s = (
            tl.load(
                CosSin_ptr + p * COS_SIN_STRIDE_R + HALF + r_offs,
                mask=r_mask,
                other=0.0,
            )
            .to(compute_dtype)
            .to(tl.float32)
        )

        o0 = (
            (y0 * c).to(compute_dtype).to(tl.float32)
            - (y1 * s).to(compute_dtype).to(tl.float32)
        ).to(compute_dtype)
        o1 = (
            (y1 * c).to(compute_dtype).to(tl.float32)
            + (y0 * s).to(compute_dtype).to(tl.float32)
        ).to(compute_dtype)

        wloc = tl.load(WriteLocs_ptr + g64).to(tl.int64)
        dst = CompBuf_ptr + wloc * COMP_STRIDE_R
        tl.store(dst + off0, o0.to(CompBuf_ptr.dtype.element_ty), mask=r_mask)
        tl.store(dst + off1, o1.to(CompBuf_ptr.dtype.element_ty), mask=r_mask)
        if TAIL > 0:
            ot = (mt * inv_rms * wt).to(compute_dtype)
            tl.store(dst + off_t, ot.to(CompBuf_ptr.dtype.element_ty), mask=t_mask)


@triton.jit(
    do_not_specialize=[
        "ROWS",
        "COLS",
        "LOGICAL_STRIDE_R",
        "TABLE_COLS",
        "PROGRAMS",
    ]
)
def _qsa_logical_to_physical_kernel(
    Logical_ptr,
    SeqIds_ptr,
    SeqLens_ptr,
    ReqPool_ptr,
    Table_ptr,
    Out_ptr,
    ROWS,
    COLS,
    LOGICAL_STRIDE_R,
    TABLE_COLS,
    PROGRAMS,
    USE_REQ_POOL: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    pid = tl.program_id(0)
    tiles_per_row = tl.cdiv(COLS, BLOCK_S)
    total_tiles = ROWS * tiles_per_row
    s_base = tl.arange(0, BLOCK_S)

    for tile in range(pid, total_tiles, PROGRAMS):
        row = tile // tiles_per_row
        s_tile = tile - row * tiles_per_row
        row64 = row.to(tl.int64)
        seq_id = tl.load(SeqIds_ptr + row64).to(tl.int64)
        row_len = tl.load(SeqLens_ptr + seq_id).to(tl.int32)
        if USE_REQ_POOL:
            table_row = tl.load(ReqPool_ptr + seq_id).to(tl.int64)
        else:
            table_row = seq_id

        s_offs = s_tile * BLOCK_S + s_base
        s_mask = s_offs < COLS
        idx = tl.load(
            Logical_ptr + row64 * LOGICAL_STRIDE_R + s_offs, mask=s_mask, other=-1
        ).to(tl.int32)
        valid = s_mask & (idx >= 0) & (idx < row_len)
        safe = tl.minimum(tl.maximum(idx, 0), TABLE_COLS - 1).to(tl.int64)
        slots = tl.load(
            Table_ptr + table_row * TABLE_COLS.to(tl.int64) + safe,
            mask=valid,
            other=-1,
        ).to(tl.int32)
        out_val = tl.where(valid, slots, -1)
        tl.store(Out_ptr + row64 * COLS + s_offs, out_val, mask=s_mask)


@triton.jit(
    do_not_specialize=[
        "NUM_TOKENS",
        "POS_STRIDE",
        "K_STRIDE_R",
        "K_BUF_STRIDE_R",
        "PROGRAMS",
    ]
)
def _qsa_index_k_store_kernel(
    K_ptr,
    Pos_ptr,
    CacheLoc_ptr,
    KeyBuf_ptr,
    RopeBuf_ptr,
    NUM_TOKENS,
    POS_STRIDE,
    K_STRIDE_R,
    K_BUF_STRIDE_R,
    PROGRAMS,
    NUM_AXES: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HEAD_DIM_PAD: tl.constexpr,
):
    pid = tl.program_id(0)
    d_offs = tl.arange(0, HEAD_DIM_PAD)
    d_mask = d_offs < HEAD_DIM
    rope_ty = RopeBuf_ptr.dtype.element_ty
    key_ty = KeyBuf_ptr.dtype.element_ty
    for tok in range(pid, NUM_TOKENS, PROGRAMS):
        tok64 = tok.to(tl.int64)
        loc = tl.load(CacheLoc_ptr + tok64).to(tl.int64)
        pos0 = tl.load(Pos_ptr + tok64).to(tl.int64)
        if NUM_AXES > 1:
            pos1 = tl.load(Pos_ptr + POS_STRIDE + tok64).to(tl.int64)
        else:
            pos1 = pos0
        if NUM_AXES > 2:
            pos2 = tl.load(Pos_ptr + 2 * POS_STRIDE + tok64).to(tl.int64)
        else:
            pos2 = pos0
        tl.store(RopeBuf_ptr + loc * 3 + 0, pos0.to(rope_ty))
        tl.store(RopeBuf_ptr + loc * 3 + 1, pos1.to(rope_ty))
        tl.store(RopeBuf_ptr + loc * 3 + 2, pos2.to(rope_ty))
        k_val = tl.load(K_ptr + tok64 * K_STRIDE_R + d_offs, mask=d_mask, other=0.0)
        tl.store(
            KeyBuf_ptr + loc * K_BUF_STRIDE_R + d_offs, k_val.to(key_ty), mask=d_mask
        )


def _validate_k_buffer(buf: torch.Tensor, name: str, head_dim: int) -> None:
    if buf.ndim != 2 or buf.shape[1] != head_dim or buf.stride(1) != 1:
        raise ValueError(
            f"{name} must be 2D row-contiguous [slots, {head_dim}], "
            f"got shape {tuple(buf.shape)} and stride {buf.stride()}"
        )


def _validate_rope_position_buffer(
    rope_position_buffer: torch.Tensor,
    num_slots: int,
    *,
    require_contiguous: bool = True,
) -> None:
    if (
        rope_position_buffer.ndim != 2
        or rope_position_buffer.shape != (num_slots, 3)
        or (require_contiguous and not rope_position_buffer.is_contiguous())
    ):
        kind = "contiguous " if require_contiguous else ""
        raise ValueError(
            f"rope_position_buffer must be {kind}[{num_slots}, 3], "
            f"got shape {tuple(rope_position_buffer.shape)}"
        )


def qsa_index_q_norm_rope_store(
    qk: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    axis_map: torch.Tensor,
    weight: torch.Tensor,
    cache_loc: torch.Tensor,
    key_state_buffer: torch.Tensor,
    rope_position_buffer: torch.Tensor,
    num_q_heads: int,
    rotary_dim: int,
    eps: float,
    is_neox_style: bool,
    q_heads_padded: Optional[int] = None,
    out_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    if qk.device.type != "npu":
        raise ValueError(f"qk must be on an NPU device, got {qk.device}")
    if qk.ndim != 2:
        raise ValueError(
            f"qk must be 2D [num_tokens, (H+1)*D], got shape {tuple(qk.shape)}"
        )
    if weight.ndim != 1:
        raise ValueError(
            f"weight must be 1D [head_dim], got shape {tuple(weight.shape)}"
        )
    num_tokens = qk.shape[0]
    head_dim = weight.shape[0]
    if num_q_heads < 0 or qk.shape[1] < (num_q_heads + 1) * head_dim:
        raise ValueError(
            f"qk width {qk.shape[1]} too small for num_q_heads={num_q_heads}, head_dim={head_dim}"
        )
    if num_q_heads == 0:
        if out_dtype is None:
            out_dtype = qk.dtype
        out_empty = torch.empty(
            (num_tokens, 0, head_dim), dtype=out_dtype, device=qk.device
        )
        if qk.dtype not in (torch.bfloat16, torch.float16):
            raise ValueError(f"Unsupported qk dtype {qk.dtype}")
        _validate_k_buffer(key_state_buffer, "key_state_buffer", head_dim)
        _validate_rope_position_buffer(
            rope_position_buffer, key_state_buffer.shape[0], require_contiguous=True
        )
        if positions.ndim == 1:
            positions = positions.unsqueeze(0)
        num_axes = positions.shape[0]
        if num_axes not in (1, 3):
            raise ValueError(
                f"positions must have 1 or 3 axes, got shape {tuple(positions.shape)}"
            )
        if num_tokens == 0:
            return out_empty
        if not qk.is_contiguous():
            qk = qk.contiguous()
        if not positions.is_contiguous():
            positions = positions.contiguous()
        if not cache_loc.is_contiguous():
            cache_loc = cache_loc.contiguous()
        cores = _vector_cores(qk.device.index or 0)
        programs = min(num_tokens, cores)
        _qsa_index_k_store_kernel[(programs,)](
            qk,
            positions,
            cache_loc,
            key_state_buffer,
            rope_position_buffer,
            num_tokens,
            positions.stride(0),
            qk.stride(0),
            key_state_buffer.stride(0),
            programs,
            NUM_AXES=num_axes,
            HEAD_DIM=head_dim,
            HEAD_DIM_PAD=triton.next_power_of_2(head_dim),
        )
        return out_empty
    if q_heads_padded is None:
        q_heads_padded = num_q_heads
    if q_heads_padded < num_q_heads:
        raise ValueError(
            f"q_heads_padded ({q_heads_padded}) must be >= num_q_heads ({num_q_heads})"
        )
    if out_dtype is None:
        out_dtype = qk.dtype
    if positions.ndim == 1:
        positions = positions.unsqueeze(0)
    num_axes = positions.shape[0]
    if num_axes not in (1, 3):
        raise ValueError(
            f"positions must have 1 or 3 axes, got shape {tuple(positions.shape)}"
        )
    if not (0 < rotary_dim <= head_dim and rotary_dim % 2 == 0):
        raise ValueError(f"invalid rotary_dim={rotary_dim} for head_dim={head_dim}")
    if cos_sin_cache.ndim != 2 or cos_sin_cache.shape[1] < rotary_dim:
        raise ValueError(
            f"cos_sin_cache must be 2D with width >= {rotary_dim}, got shape {tuple(cos_sin_cache.shape)}"
        )
    if axis_map.numel() < rotary_dim // 2:
        raise ValueError(
            f"axis_map must have at least {rotary_dim // 2} elements, got {axis_map.numel()}"
        )
    if qk.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(f"Unsupported qk dtype {qk.dtype}")
    if out_dtype != qk.dtype:
        raise ValueError(
            f"NPU qsa_index_q_norm_rope_store requires out_dtype == qk.dtype, got {out_dtype} vs {qk.dtype}"
        )
    if not qk.is_contiguous():
        qk = qk.contiguous()
    if positions.stride(-1) != 1:
        positions = positions.contiguous()
    if not cos_sin_cache.is_contiguous():
        cos_sin_cache = cos_sin_cache.contiguous()
    if not axis_map.is_contiguous():
        axis_map = axis_map.contiguous()
    if not weight.is_contiguous():
        weight = weight.contiguous()
    if not cache_loc.is_contiguous():
        cache_loc = cache_loc.contiguous()
    _validate_k_buffer(key_state_buffer, "key_state_buffer", head_dim)
    _validate_rope_position_buffer(
        rope_position_buffer, key_state_buffer.shape[0], require_contiguous=True
    )

    q_out = torch.empty(
        (num_tokens, q_heads_padded, head_dim), dtype=out_dtype, device=qk.device
    )
    if num_tokens == 0:
        return q_out

    half = rotary_dim // 2
    tail = head_dim - rotary_dim
    head_pad = triton.next_power_of_2(head_dim)
    half_pad = triton.next_power_of_2(half)
    tail_pad = triton.next_power_of_2(max(tail, 1))
    # Triton-Ascend 3.2.x + CANN 9.1.0 (A3) lowers masked strided-2 stores
    # (interleaved RoPE with non-power-of-2 half = rotary_dim // 2) into
    # hfusion.interleave + non-pow2 extract_slice, which fails hfusion-simplify-ops.
    if not is_neox_style and half != half_pad and _TRITON_VER < (3, 3):
        from sgl_kernel_npu.implementation.torch_native.indexer import (
            qsa_prep as _native_qsa_prep,
        )

        return _native_qsa_prep.qsa_index_q_norm_rope_store(
            qk,
            positions,
            cos_sin_cache,
            axis_map,
            weight,
            cache_loc,
            key_state_buffer,
            rope_position_buffer,
            num_q_heads,
            rotary_dim,
            eps,
            is_neox_style,
            q_heads_padded=q_heads_padded,
            out_dtype=out_dtype,
        )
    cores = _vector_cores(qk.device.index or 0)
    programs = min(num_tokens, cores)
    pos_stride = positions.stride(0) if num_axes > 1 else 0

    _qsa_index_q_prep_kernel[(programs,)](
        qk,
        q_out,
        weight,
        cos_sin_cache,
        axis_map,
        positions,
        cache_loc,
        key_state_buffer,
        rope_position_buffer,
        num_tokens,
        pos_stride,
        qk.stride(0),
        key_state_buffer.stride(0),
        cos_sin_cache.stride(0),
        head_dim,
        float(eps),
        programs,
        NUM_AXES=num_axes,
        NUM_Q_HEADS=num_q_heads,
        Q_HEADS_PADDED=q_heads_padded,
        HEAD_DIM=head_dim,
        HEAD_PAD=head_pad,
        ROTARY_DIM=rotary_dim,
        HALF=half,
        HALF_PAD=half_pad,
        TAIL=tail,
        TAIL_PAD=tail_pad,
        IS_NEOX=bool(is_neox_style),
        USE_RT_HEAD_DIM=(not bool(is_neox_style) and _TRITON_VER < (3, 3)),
    )
    return q_out


def qsa_index_k_compress_store(
    key_state_buffer: torch.Tensor,
    group_locs: torch.Tensor,
    rope_position_buffer: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    axis_map: torch.Tensor,
    weight: torch.Tensor,
    write_locs: torch.Tensor,
    compressed_k_buffer: torch.Tensor,
    compress_ratio: int,
    rotary_dim: int,
    eps: float,
    is_neox_style: bool,
) -> None:
    if key_state_buffer.device.type != "npu":
        raise ValueError(
            f"key_state_buffer must be on an NPU device, got {key_state_buffer.device}"
        )
    if group_locs.ndim != 2 or group_locs.shape[1] != compress_ratio:
        raise ValueError(
            f"group_locs must have shape [num_groups, {compress_ratio}], got {tuple(group_locs.shape)}"
        )
    num_groups = group_locs.shape[0]
    if write_locs.ndim != 1 or write_locs.shape[0] != num_groups:
        raise ValueError(
            f"write_locs must have shape [{num_groups}], got {tuple(write_locs.shape)}"
        )
    if weight.ndim != 1:
        raise ValueError(
            f"weight must be 1D [head_dim], got shape {tuple(weight.shape)}"
        )
    head_dim = weight.shape[0]
    if not (0 < rotary_dim <= head_dim and rotary_dim % 2 == 0):
        raise ValueError(f"invalid rotary_dim={rotary_dim} for head_dim={head_dim}")
    if cos_sin_cache.ndim != 2 or cos_sin_cache.shape[1] < rotary_dim:
        raise ValueError(
            f"cos_sin_cache must be 2D with width >= {rotary_dim}, got shape {tuple(cos_sin_cache.shape)}"
        )
    if axis_map.numel() < rotary_dim // 2:
        raise ValueError(
            f"axis_map must have at least {rotary_dim // 2} elements, got {axis_map.numel()}"
        )
    if compress_ratio < 2:
        raise ValueError(f"compress_ratio must be >= 2, got {compress_ratio}")
    if key_state_buffer.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(f"Unsupported key_state_buffer dtype {key_state_buffer.dtype}")
    if compressed_k_buffer.dtype != key_state_buffer.dtype:
        raise ValueError(
            "NPU qsa_index_k_compress_store requires matching dtypes, "
            f"got {compressed_k_buffer.dtype} vs {key_state_buffer.dtype}"
        )
    _validate_k_buffer(key_state_buffer, "key_state_buffer", head_dim)
    _validate_k_buffer(compressed_k_buffer, "compressed_k_buffer", head_dim)
    _validate_rope_position_buffer(
        rope_position_buffer, key_state_buffer.shape[0], require_contiguous=False
    )
    if num_groups == 0:
        return
    if not group_locs.is_contiguous():
        group_locs = group_locs.contiguous()
    if not write_locs.is_contiguous():
        write_locs = write_locs.contiguous()
    if not rope_position_buffer.is_contiguous():
        rope_position_buffer = rope_position_buffer.contiguous()
    if not cos_sin_cache.is_contiguous():
        cos_sin_cache = cos_sin_cache.contiguous()
    if not axis_map.is_contiguous():
        axis_map = axis_map.contiguous()
    if not weight.is_contiguous():
        weight = weight.contiguous()

    half = rotary_dim // 2
    tail = head_dim - rotary_dim
    half_pad = triton.next_power_of_2(half)
    tail_pad = triton.next_power_of_2(max(tail, 1))
    # Triton-Ascend 3.2.x + CANN 9.1.0 (A3) fails hfusion-simplify-ops on
    # hfusion.interleave + non-pow2 extract_slice for non-power-of-2 half.
    if not is_neox_style and half != half_pad and _TRITON_VER < (3, 3):
        from sgl_kernel_npu.implementation.torch_native.indexer import (
            qsa_prep as _native_qsa_prep,
        )

        return _native_qsa_prep.qsa_index_k_compress_store(
            key_state_buffer,
            group_locs,
            rope_position_buffer,
            cos_sin_cache,
            axis_map,
            weight,
            write_locs,
            compressed_k_buffer,
            compress_ratio,
            rotary_dim,
            eps,
            is_neox_style,
        )
    cores = _vector_cores(key_state_buffer.device.index or 0)
    programs = min(num_groups, cores)

    _qsa_index_k_compress_kernel[(programs,)](
        key_state_buffer,
        group_locs,
        rope_position_buffer,
        cos_sin_cache,
        axis_map,
        weight,
        write_locs,
        compressed_k_buffer,
        num_groups,
        key_state_buffer.stride(0),
        compressed_k_buffer.stride(0),
        cos_sin_cache.stride(0),
        float(eps),
        programs,
        COMPRESS_RATIO=int(compress_ratio),
        HEAD_DIM=head_dim,
        ROTARY_DIM=rotary_dim,
        HALF=half,
        HALF_PAD=half_pad,
        TAIL=tail,
        TAIL_PAD=tail_pad,
        IS_NEOX=bool(is_neox_style),
    )


@triton.jit(
    do_not_specialize=[
        "ROWS",
        "COLS",
        "TABLE_COLS",
        "DENSE_LIMIT",
        "PROGRAMS",
    ]
)
def _qsa_l2p_dense_prefix_pass(
    SeqIds_ptr,
    SeqLens_ptr,
    QueryPos_ptr,
    ReqPool_ptr,
    Table_ptr,
    Out_ptr,
    ROWS,
    COLS,
    TABLE_COLS,
    DENSE_LIMIT,
    PROGRAMS,
    USE_REQ_POOL: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    """Contiguous DMA fast path (no indirect gather in IR) for dense short rows."""
    pid = tl.program_id(0)
    tiles_per_row = tl.cdiv(COLS, BLOCK_S)
    total_tiles = ROWS * tiles_per_row
    s_base = tl.arange(0, BLOCK_S)
    neg1 = tl.full((BLOCK_S,), -1, tl.int32)
    for tile in range(pid, total_tiles, PROGRAMS):
        row = tile // tiles_per_row
        s_tile = tile - row * tiles_per_row
        row64 = row.to(tl.int64)
        s0 = s_tile * BLOCK_S
        seq_id = tl.load(SeqIds_ptr + row64).to(tl.int64)
        row_len = tl.load(SeqLens_ptr + seq_id).to(tl.int32)
        if (row_len <= DENSE_LIMIT) & (row_len <= TABLE_COLS):
            s_offs = s0 + s_base
            s_mask = s_offs < COLS
            qpos = tl.load(QueryPos_ptr + row64).to(tl.int32)
            vis = tl.minimum(qpos + 1, row_len)
            if s0 >= vis:
                tl.store(Out_ptr + row64 * COLS + s_offs, neg1, mask=s_mask)
            else:
                if USE_REQ_POOL:
                    table_row = tl.load(ReqPool_ptr + seq_id).to(tl.int64)
                else:
                    table_row = seq_id
                vals = tl.load(
                    Table_ptr + table_row * TABLE_COLS.to(tl.int64) + s_offs,
                    mask=s_mask & (s_offs < TABLE_COLS),
                    other=-1,
                ).to(tl.int32)
                tl.store(
                    Out_ptr + row64 * COLS + s_offs,
                    tl.where(s_offs < vis, vals, -1),
                    mask=s_mask,
                )


@triton.jit(
    do_not_specialize=[
        "ROWS",
        "COLS",
        "LOGICAL_STRIDE_R",
        "TABLE_COLS",
        "DENSE_LIMIT",
        "PROGRAMS",
    ]
)
def _qsa_l2p_sparse_only_pass(
    Logical_ptr,
    SeqIds_ptr,
    SeqLens_ptr,
    ReqPool_ptr,
    Table_ptr,
    Out_ptr,
    ROWS,
    COLS,
    LOGICAL_STRIDE_R,
    TABLE_COLS,
    DENSE_LIMIT,
    PROGRAMS,
    USE_REQ_POOL: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    """Indirect-gather pass only for rows not handled by _qsa_l2p_dense_prefix_pass."""
    pid = tl.program_id(0)
    tiles_per_row = tl.cdiv(COLS, BLOCK_S)
    total_tiles = ROWS * tiles_per_row
    s_base = tl.arange(0, BLOCK_S)
    for tile in range(pid, total_tiles, PROGRAMS):
        row = tile // tiles_per_row
        s_tile = tile - row * tiles_per_row
        row64 = row.to(tl.int64)
        s0 = s_tile * BLOCK_S
        seq_id = tl.load(SeqIds_ptr + row64).to(tl.int64)
        row_len = tl.load(SeqLens_ptr + seq_id).to(tl.int32)
        if (row_len > DENSE_LIMIT) | (row_len > TABLE_COLS):
            if USE_REQ_POOL:
                table_row = tl.load(ReqPool_ptr + seq_id).to(tl.int64)
            else:
                table_row = seq_id
            s_offs = s0 + s_base
            s_mask = s_offs < COLS
            idx = tl.load(
                Logical_ptr + row64 * LOGICAL_STRIDE_R + s_offs,
                mask=s_mask,
                other=-1,
            ).to(tl.int32)
            valid = s_mask & (idx >= 0) & (idx < row_len)
            safe = tl.minimum(tl.maximum(idx, 0), TABLE_COLS - 1).to(tl.int64)
            slots = tl.load(
                Table_ptr + table_row * TABLE_COLS.to(tl.int64) + safe,
                mask=valid,
                other=-1,
            ).to(tl.int32)
            out_val = tl.where(valid, slots, -1)
            tl.store(Out_ptr + row64 * COLS + s_offs, out_val, mask=s_mask)


@triton.jit(
    do_not_specialize=[
        "ROWS",
        "OUT_COLS",
        "K_BLK",
        "BLOCKS_STRIDE_R",
        "TABLE_COLS",
        "DENSE_LIMIT",
        "PROGRAMS",
    ]
)
def _qsa_l2p_blocks_sparse_only_pass(
    Blocks_ptr,
    SeqIds_ptr,
    SeqLens_ptr,
    QueryPos_ptr,
    ReqPool_ptr,
    Table_ptr,
    Out_ptr,
    ROWS,
    OUT_COLS,
    K_BLK,
    BLOCKS_STRIDE_R,
    TABLE_COLS,
    DENSE_LIMIT,
    PROGRAMS,
    RATIO: tl.constexpr,
    TAIL_PAD: tl.constexpr,
    USE_REQ_POOL: tl.constexpr,
    B_TILE: tl.constexpr,
):
    """Fused block-expansion + physical-slot lookup for sparse rows (> DENSE_LIMIT).

    Loads B_TILE contiguous block IDs per tile and stores each intra-block offset r
    contiguously (exact same multiset of physical slots for attention, zero gather on
    Blocks_ptr, zero regression at R=128 long contexts).
    """
    BLOCK_S: tl.constexpr = B_TILE * RATIO
    pid = tl.program_id(0)
    tiles_per_row = tl.cdiv(OUT_COLS, BLOCK_S)
    total_tiles = ROWS * tiles_per_row
    b_base = tl.arange(0, B_TILE)
    t_base = tl.arange(0, TAIL_PAD)
    main_cols = K_BLK * RATIO
    for tile in range(pid, total_tiles, PROGRAMS):
        row = tile // tiles_per_row
        s_tile = tile - row * tiles_per_row
        row64 = row.to(tl.int64)
        s0 = s_tile * BLOCK_S
        seq_id = tl.load(SeqIds_ptr + row64).to(tl.int64)
        row_len = tl.load(SeqLens_ptr + seq_id).to(tl.int32)
        if (row_len > DENSE_LIMIT) | (row_len > TABLE_COLS):
            if USE_REQ_POOL:
                table_row = tl.load(ReqPool_ptr + seq_id).to(tl.int64)
            else:
                table_row = seq_id
            table_base = Table_ptr + table_row * TABLE_COLS.to(tl.int64)
            out_base = Out_ptr + row64 * OUT_COLS
            if s0 < main_cols:
                b0 = s0 // RATIO
                n_blk = tl.minimum(K_BLK - b0, B_TILE)
                b_offs = b0 + b_base
                b_mask = b_base < n_blk
                blk_id = tl.load(
                    Blocks_ptr + row64 * BLOCKS_STRIDE_R + b_offs.to(tl.int64),
                    mask=b_mask,
                    other=-1,
                ).to(tl.int32)
                for r in tl.static_range(RATIO):
                    tok = tl.where(blk_id >= 0, blk_id * RATIO + r, -1)
                    valid = b_mask & (tok >= 0) & (tok < row_len)
                    safe = tl.minimum(tl.maximum(tok, 0), TABLE_COLS - 1).to(tl.int64)
                    slots = tl.load(
                        table_base + safe,
                        mask=valid,
                        other=-1,
                    ).to(tl.int32)
                    tl.store(
                        out_base + s0 + r * n_blk + b_base,
                        tl.where(valid, slots, -1),
                        mask=b_mask,
                    )
            if s0 + BLOCK_S > main_cols:
                qpos = tl.load(QueryPos_ptr + row64).to(tl.int32)
                vis = tl.minimum(qpos + 1, row_len)
                tail_start = (vis // RATIO) * RATIO
                tail_count = tl.maximum(vis - tail_start, 0)
                t_mask = t_base < (OUT_COLS - main_cols)
                tok = tl.where(t_base < tail_count, tail_start + t_base, -1)
                valid = t_mask & (tok >= 0) & (tok < row_len)
                safe = tl.minimum(tl.maximum(tok, 0), TABLE_COLS - 1).to(tl.int64)
                slots = tl.load(
                    table_base + safe,
                    mask=valid,
                    other=-1,
                ).to(tl.int32)
                tl.store(
                    out_base + main_cols + t_base,
                    tl.where(valid, slots, -1),
                    mask=t_mask,
                )


def qsa_logical_to_physical(
    logical_indices: torch.Tensor,
    sequence_ids: torch.Tensor,
    sequence_lengths: torch.Tensor,
    table: torch.Tensor,
    row_req_pool_indices: Optional[torch.Tensor] = None,
    query_positions: Optional[torch.Tensor] = None,
    dense_prefix_limit: int = 0,
    block_compress_ratio: int = 1,
) -> torch.Tensor:
    if logical_indices.device.type != "npu":
        raise ValueError(
            f"logical_indices must be on an NPU device, got {logical_indices.device}"
        )
    if logical_indices.ndim != 2:
        raise ValueError(
            f"logical_indices must be 2D [rows, cols], got shape {tuple(logical_indices.shape)}"
        )
    if table.ndim != 2:
        raise ValueError(
            f"table must be 2D [num_rows, table_cols], got shape {tuple(table.shape)}"
        )
    if sequence_ids.numel() != logical_indices.shape[0]:
        raise ValueError(
            f"sequence_ids length ({sequence_ids.numel()}) must match logical_indices rows ({logical_indices.shape[0]})"
        )
    if logical_indices.stride(1) != 1:
        logical_indices = logical_indices.contiguous()
    if not sequence_ids.is_contiguous():
        sequence_ids = sequence_ids.contiguous()
    if not sequence_lengths.is_contiguous():
        sequence_lengths = sequence_lengths.contiguous()
    if not table.is_contiguous():
        table = table.contiguous()
    use_req_pool = row_req_pool_indices is not None
    if use_req_pool and not row_req_pool_indices.is_contiguous():
        row_req_pool_indices = row_req_pool_indices.contiguous()

    ratio = int(block_compress_ratio)
    if ratio < 1:
        raise ValueError(f"block_compress_ratio must be >= 1, got {ratio}")

    rows, in_cols = logical_indices.shape
    cols = in_cols * ratio + ratio - 1 if ratio > 1 else in_cols
    out = torch.empty((rows, cols), dtype=torch.int32, device=logical_indices.device)
    if rows == 0 or cols == 0:
        return out
    table_cols = table.shape[1]
    if table_cols <= 0:
        out.fill_(-1)
        return out

    cores = _vector_cores(logical_indices.device.index or 0)
    is_arch22 = _is_arch22()
    if ratio > 1 and query_positions is not None and query_positions.numel() >= rows:
        qpos = query_positions[:rows]
        if not qpos.is_contiguous():
            qpos = qpos.contiguous()
        eff_dense_limit = dense_prefix_limit if dense_prefix_limit > 0 else 0
        b_tile = 128
        block_s = b_tile * ratio
        dense_block_s = 512 if is_arch22 else (512 if cols <= 1024 else 1024)
        req_arg = row_req_pool_indices if use_req_pool else sequence_ids
        if eff_dense_limit > 0:
            dense_tiles = triton.cdiv(cols, dense_block_s)
            dense_progs = min(rows * dense_tiles, cores)
            _qsa_l2p_dense_prefix_pass[(dense_progs,)](
                sequence_ids,
                sequence_lengths,
                qpos,
                req_arg,
                table,
                out,
                rows,
                cols,
                table_cols,
                eff_dense_limit,
                dense_progs,
                USE_REQ_POOL=use_req_pool,
                BLOCK_S=dense_block_s,
            )
        sparse_tiles = triton.cdiv(cols, block_s)
        sparse_progs = min(rows * sparse_tiles, cores)
        tail_pad = triton.next_power_of_2(ratio)
        _qsa_l2p_blocks_sparse_only_pass[(sparse_progs,)](
            logical_indices,
            sequence_ids,
            sequence_lengths,
            qpos,
            req_arg,
            table,
            out,
            rows,
            cols,
            in_cols,
            logical_indices.stride(0),
            table_cols,
            eff_dense_limit,
            sparse_progs,
            RATIO=ratio,
            TAIL_PAD=tail_pad,
            USE_REQ_POOL=use_req_pool,
            B_TILE=b_tile,
        )
        return out

    if ratio > 1:
        raise ValueError(
            "block_compress_ratio > 1 requires query_positions with length >= rows"
        )

    if (
        is_arch22
        and query_positions is not None
        and dense_prefix_limit > 0
        and query_positions.numel() >= rows
    ):
        qpos = query_positions[:rows]
        if not qpos.is_contiguous():
            qpos = qpos.contiguous()
        block_s = 512
        tiles_per_row = triton.cdiv(cols, block_s)
        programs = min(rows * tiles_per_row, cores)
        req_arg = row_req_pool_indices if use_req_pool else sequence_ids
        _qsa_l2p_dense_prefix_pass[(programs,)](
            sequence_ids,
            sequence_lengths,
            qpos,
            req_arg,
            table,
            out,
            rows,
            cols,
            table_cols,
            dense_prefix_limit,
            programs,
            USE_REQ_POOL=use_req_pool,
            BLOCK_S=block_s,
        )
        _qsa_l2p_sparse_only_pass[(programs,)](
            logical_indices,
            sequence_ids,
            sequence_lengths,
            req_arg,
            table,
            out,
            rows,
            cols,
            logical_indices.stride(0),
            table_cols,
            dense_prefix_limit,
            programs,
            USE_REQ_POOL=use_req_pool,
            BLOCK_S=block_s,
        )
        return out

    block_s = 512 if cols <= 1024 else 1024
    tiles_per_row = triton.cdiv(cols, block_s)
    programs = min(rows * tiles_per_row, cores)

    _qsa_logical_to_physical_kernel[(programs,)](
        logical_indices,
        sequence_ids,
        sequence_lengths,
        row_req_pool_indices if use_req_pool else sequence_ids,
        table,
        out,
        rows,
        cols,
        logical_indices.stride(0),
        table_cols,
        programs,
        USE_REQ_POOL=use_req_pool,
        BLOCK_S=block_s,
    )
    return out
