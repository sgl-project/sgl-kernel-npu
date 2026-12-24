# SPDX-License-Identifier: Apache-2.0
"""Adapted from the vLLM NPU plugin, linearnorm/qsa_rmsnorm_mrope.py."""

import torch
import triton
import triton.language as tl

from ..utils.triton_utils import get_device_properties

_MAX_BLOCK_T = 64
_MAX_BLOCK_H = 16
_MAX_GRID_DIM = 65535


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "num_heads",
        "input_stride_token",
        "input_stride_head",
        "cos_sin_stride_axis",
        "cos_sin_stride_token",
        "output_stride_token",
        "output_stride_head",
        "position_stride_axis",
        "position_stride_token",
        "cache_rows",
        "eps",
        "mrope_section_h",
        "mrope_section_w",
    ]
)
def _qsa_rmsnorm_mrope_token_kernel(
    input_ptr,
    weight_ptr,
    cos_sin_ptr,
    positions_ptr,
    output_ptr,
    num_tokens,
    num_heads,
    input_stride_token,
    input_stride_head,
    cos_sin_stride_axis,
    cos_sin_stride_token,
    output_stride_token,
    output_stride_head,
    position_stride_axis,
    position_stride_token,
    cache_rows,
    eps,
    mrope_section_h,
    mrope_section_w,
    lookup_positions: tl.constexpr,
    head_dim: tl.constexpr,
    rope_dim: tl.constexpr,
    has_mrope: tl.constexpr,
    HAS_TAIL: tl.constexpr,
    EXACT_TAIL: tl.constexpr,
    TAIL_BLOCK: tl.constexpr,
    SINGLE_HEAD: tl.constexpr,
    EXACT_H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Persistent token-loop kernel with preloaded weights, 1D contiguous cos/sin
    loads, single-pass input/output HBM traffic, and 2D head vectorization.
    """
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    half_rope: tl.constexpr = rope_dim // 2
    tail_dim: tl.constexpr = head_dim - rope_dim
    r_offs = tl.arange(0, half_rope)

    w0 = tl.load(weight_ptr + r_offs).to(tl.float32) + 1.0
    w1 = tl.load(weight_ptr + half_rope + r_offs).to(tl.float32) + 1.0
    if HAS_TAIL:
        tail_offs = tl.arange(0, TAIL_BLOCK)
        if EXACT_TAIL:
            wt = tl.load(weight_ptr + rope_dim + tail_offs).to(tl.float32) + 1.0
        else:
            tail_mask = tail_offs < tail_dim
            wt = (
                tl.load(
                    weight_ptr + rope_dim + tail_offs, mask=tail_mask, other=0.0
                ).to(tl.float32)
                + 1.0
            )

    if has_mrope:
        h_axis_mask = (r_offs % 3 == 1) & (r_offs < mrope_section_h * 3)
        w_axis_mask = (r_offs % 3 == 2) & (r_offs < mrope_section_w * 3)

    if not SINGLE_HEAD:
        h_local = tl.arange(0, BLOCK_H)

    for tok_id in range(pid, num_tokens, num_progs):
        tok_i64 = tl.cast(tok_id, tl.int64)
        if has_mrope:
            if lookup_positions:
                p_base = tok_i64 * position_stride_token
                pt = tl.load(positions_ptr + p_base).to(tl.int64)
                ph = tl.load(positions_ptr + p_base + position_stride_axis).to(tl.int64)
                pw = tl.load(
                    positions_ptr + p_base + position_stride_axis + position_stride_axis
                ).to(tl.int64)
                # The 2-D ATen lookup accepts negative positions.
                pt = tl.where(pt < 0, pt + cache_rows, pt)
                ph = tl.where(ph < 0, ph + cache_rows, ph)
                pw = tl.where(pw < 0, pw + cache_rows, pw)
                ok_t = (pt >= 0) & (pt < cache_rows)
                ok_h = (ph >= 0) & (ph < cache_rows)
                ok_w = (pw >= 0) & (pw < cache_rows)
                tl.device_assert(ok_t & ok_h & ok_w, "QSA MRoPE position out of range")
                t_row = cos_sin_ptr + pt * cos_sin_stride_token + r_offs
                h_row = cos_sin_ptr + ph * cos_sin_stride_token + r_offs
                w_row = cos_sin_ptr + pw * cos_sin_stride_token + r_offs
                cos_t = tl.load(t_row, mask=ok_t, other=0.0)
                cos_h = tl.load(h_row, mask=ok_h, other=0.0)
                cos_w = tl.load(w_row, mask=ok_w, other=0.0)
                cos = (
                    tl.where(h_axis_mask, cos_h, tl.where(w_axis_mask, cos_w, cos_t))
                    .to(tl.bfloat16)
                    .to(tl.float32)
                )
                sin_t = tl.load(t_row + half_rope, mask=ok_t, other=0.0)
                sin_h = tl.load(h_row + half_rope, mask=ok_h, other=0.0)
                sin_w = tl.load(w_row + half_rope, mask=ok_w, other=0.0)
                sin = (
                    tl.where(h_axis_mask, sin_h, tl.where(w_axis_mask, sin_w, sin_t))
                    .to(tl.bfloat16)
                    .to(tl.float32)
                )
            else:
                c_row = cos_sin_ptr + tok_i64 * cos_sin_stride_token + r_offs
                cos_t = tl.load(c_row)
                cos_h = tl.load(c_row + cos_sin_stride_axis)
                cos_w = tl.load(c_row + cos_sin_stride_axis + cos_sin_stride_axis)
                cos = tl.where(
                    h_axis_mask, cos_h, tl.where(w_axis_mask, cos_w, cos_t)
                ).to(tl.float32)
                sin_t = tl.load(c_row + half_rope)
                sin_h = tl.load(c_row + cos_sin_stride_axis + half_rope)
                sin_w = tl.load(
                    c_row + cos_sin_stride_axis + cos_sin_stride_axis + half_rope
                )
                sin = tl.where(
                    h_axis_mask, sin_h, tl.where(w_axis_mask, sin_w, sin_t)
                ).to(tl.float32)
        else:
            c_row = cos_sin_ptr + tok_i64 * cos_sin_stride_token + r_offs
            cos = tl.load(c_row).to(tl.float32)
            sin = tl.load(c_row + half_rope).to(tl.float32)

        in_tok = input_ptr + tok_i64 * input_stride_token
        out_tok = output_ptr + tok_i64 * output_stride_token

        if SINGLE_HEAD:
            x0 = tl.load(in_tok + r_offs).to(tl.float32)
            x1 = tl.load(in_tok + half_rope + r_offs).to(tl.float32)
            sq = tl.sum(x0 * x0, axis=0) + tl.sum(x1 * x1, axis=0)
            if HAS_TAIL:
                if EXACT_TAIL:
                    xt = tl.load(in_tok + rope_dim + tail_offs).to(tl.float32)
                else:
                    xt = tl.load(
                        in_tok + rope_dim + tail_offs, mask=tail_mask, other=0.0
                    ).to(tl.float32)
                sq += tl.sum(xt * xt, axis=0)
            rstd = tl.rsqrt(sq / head_dim + eps)
            n0 = (x0 * rstd * w0).to(tl.bfloat16)
            n1 = (x1 * rstd * w1).to(tl.bfloat16)
            rot0 = ((n0 * cos).to(tl.bfloat16) - (n1 * sin).to(tl.bfloat16)).to(
                tl.bfloat16
            )
            rot1 = ((n1 * cos).to(tl.bfloat16) + (n0 * sin).to(tl.bfloat16)).to(
                tl.bfloat16
            )
            tl.store(out_tok + r_offs, rot0)
            tl.store(out_tok + half_rope + r_offs, rot1)
            if HAS_TAIL:
                nt = (xt * rstd * wt).to(tl.bfloat16)
                if EXACT_TAIL:
                    tl.store(out_tok + rope_dim + tail_offs, nt)
                else:
                    tl.store(out_tok + rope_dim + tail_offs, nt, mask=tail_mask)
        else:
            for h_start in range(0, num_heads, BLOCK_H):
                h_ids = h_start + h_local
                h_i64 = h_ids.to(tl.int64)[:, None]
                in_rows = in_tok + h_i64 * input_stride_head
                out_rows = out_tok + h_i64 * output_stride_head
                if EXACT_H:
                    x0 = tl.load(in_rows + r_offs[None, :]).to(tl.float32)
                    x1 = tl.load(in_rows + (half_rope + r_offs)[None, :]).to(tl.float32)
                else:
                    hm = (h_ids < num_heads)[:, None]
                    x0 = tl.load(in_rows + r_offs[None, :], mask=hm, other=0.0).to(
                        tl.float32
                    )
                    x1 = tl.load(
                        in_rows + (half_rope + r_offs)[None, :], mask=hm, other=0.0
                    ).to(tl.float32)
                sq = tl.sum(x0 * x0, axis=1) + tl.sum(x1 * x1, axis=1)
                if HAS_TAIL:
                    if EXACT_H and EXACT_TAIL:
                        xt = tl.load(in_rows + (rope_dim + tail_offs)[None, :]).to(
                            tl.float32
                        )
                    elif EXACT_H:
                        tm2 = tail_mask[None, :]
                        xt = tl.load(
                            in_rows + (rope_dim + tail_offs)[None, :],
                            mask=tm2,
                            other=0.0,
                        ).to(tl.float32)
                    elif EXACT_TAIL:
                        xt = tl.load(
                            in_rows + (rope_dim + tail_offs)[None, :],
                            mask=hm,
                            other=0.0,
                        ).to(tl.float32)
                    else:
                        tm2 = hm & tail_mask[None, :]
                        xt = tl.load(
                            in_rows + (rope_dim + tail_offs)[None, :],
                            mask=tm2,
                            other=0.0,
                        ).to(tl.float32)
                    sq += tl.sum(xt * xt, axis=1)
                rstd = tl.rsqrt(sq / head_dim + eps)[:, None]
                n0 = (x0 * rstd * w0[None, :]).to(tl.bfloat16)
                n1 = (x1 * rstd * w1[None, :]).to(tl.bfloat16)
                rot0 = (
                    (n0 * cos[None, :]).to(tl.bfloat16)
                    - (n1 * sin[None, :]).to(tl.bfloat16)
                ).to(tl.bfloat16)
                rot1 = (
                    (n1 * cos[None, :]).to(tl.bfloat16)
                    + (n0 * sin[None, :]).to(tl.bfloat16)
                ).to(tl.bfloat16)
                if EXACT_H:
                    tl.store(out_rows + r_offs[None, :], rot0)
                    tl.store(out_rows + (half_rope + r_offs)[None, :], rot1)
                else:
                    tl.store(out_rows + r_offs[None, :], rot0, mask=hm)
                    tl.store(out_rows + (half_rope + r_offs)[None, :], rot1, mask=hm)
                if HAS_TAIL:
                    nt = (xt * rstd * wt[None, :]).to(tl.bfloat16)
                    if EXACT_H and EXACT_TAIL:
                        tl.store(out_rows + (rope_dim + tail_offs)[None, :], nt)
                    elif EXACT_H:
                        tl.store(
                            out_rows + (rope_dim + tail_offs)[None, :], nt, mask=tm2
                        )
                    elif EXACT_TAIL:
                        tl.store(
                            out_rows + (rope_dim + tail_offs)[None, :], nt, mask=hm
                        )
                    else:
                        tl.store(
                            out_rows + (rope_dim + tail_offs)[None, :], nt, mask=tm2
                        )


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "num_blocks",
        "num_heads",
        "input_stride_token",
        "input_stride_head",
        "cos_sin_stride_axis",
        "cos_sin_stride_token",
        "output_stride_token",
        "output_stride_head",
        "eps",
        "mrope_section_h",
        "mrope_section_w",
    ]
)
def _qsa_rmsnorm_mrope_tiled_kernel(
    input_ptr,
    weight_ptr,
    cos_sin_ptr,
    output_ptr,
    num_tokens,
    num_blocks,
    num_heads,
    input_stride_token,
    input_stride_head,
    cos_sin_stride_axis,
    cos_sin_stride_token,
    output_stride_token,
    output_stride_head,
    eps,
    mrope_section_h,
    mrope_section_w,
    head_dim: tl.constexpr,
    rope_dim: tl.constexpr,
    has_mrope: tl.constexpr,
    HAS_TAIL: tl.constexpr,
    EXACT_TAIL: tl.constexpr,
    TAIL_BLOCK: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    """Persistent multi-token tiled kernel for pre-gathered/text prefill batches
    (`num_tokens > num_vectorcore`). Preloads weights once per core, loads
    `cos`/`sin` once per token block across all heads, and avoids redundant
    input reads and output overwrites.
    """
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    half_rope: tl.constexpr = rope_dim // 2
    tail_dim: tl.constexpr = head_dim - rope_dim
    r_offs = tl.arange(0, half_rope)
    t_local = tl.arange(0, BLOCK_T)

    w0 = tl.load(weight_ptr + r_offs).to(tl.float32) + 1.0
    w1 = tl.load(weight_ptr + half_rope + r_offs).to(tl.float32) + 1.0
    if HAS_TAIL:
        tail_offs = tl.arange(0, TAIL_BLOCK)
        if EXACT_TAIL:
            wt = tl.load(weight_ptr + rope_dim + tail_offs).to(tl.float32) + 1.0
        else:
            tail_mask = tail_offs < tail_dim
            wt = (
                tl.load(
                    weight_ptr + rope_dim + tail_offs, mask=tail_mask, other=0.0
                ).to(tl.float32)
                + 1.0
            )

    if has_mrope:
        h_axis_mask = (r_offs % 3 == 1) & (r_offs < mrope_section_h * 3)
        w_axis_mask = (r_offs % 3 == 2) & (r_offs < mrope_section_w * 3)

    for blk in range(pid, num_blocks, num_progs):
        tok_ids = tl.cast(blk, tl.int64) * BLOCK_T + t_local.to(tl.int64)
        tok_mask = tok_ids < num_tokens
        mask_2d = tok_mask[:, None]

        c_base = cos_sin_ptr + tok_ids[:, None] * cos_sin_stride_token + r_offs[None, :]
        if has_mrope:
            # Resolve cos before loading sin to halve peak MRoPE axis UB footprint.
            cos_t = tl.load(c_base, mask=mask_2d, other=0.0)
            cos_h = tl.load(c_base + cos_sin_stride_axis, mask=mask_2d, other=0.0)
            cos_w = tl.load(
                c_base + cos_sin_stride_axis + cos_sin_stride_axis,
                mask=mask_2d,
                other=0.0,
            )
            cos = tl.where(
                h_axis_mask[None, :],
                cos_h,
                tl.where(w_axis_mask[None, :], cos_w, cos_t),
            ).to(tl.float32)
            sin_t = tl.load(c_base + half_rope, mask=mask_2d, other=0.0)
            sin_h = tl.load(
                c_base + cos_sin_stride_axis + half_rope, mask=mask_2d, other=0.0
            )
            sin_w = tl.load(
                c_base + cos_sin_stride_axis + cos_sin_stride_axis + half_rope,
                mask=mask_2d,
                other=0.0,
            )
            sin = tl.where(
                h_axis_mask[None, :],
                sin_h,
                tl.where(w_axis_mask[None, :], sin_w, sin_t),
            ).to(tl.float32)
        else:
            cos = tl.load(c_base, mask=mask_2d, other=0.0).to(tl.float32)
            sin = tl.load(c_base + half_rope, mask=mask_2d, other=0.0).to(tl.float32)

        in_tok_base = tok_ids * input_stride_token
        out_tok_base = tok_ids * output_stride_token

        for head_id in range(0, num_heads):
            head_i64 = tl.cast(head_id, tl.int64)
            in_row = input_ptr + (in_tok_base + head_i64 * input_stride_head)[:, None]
            out_row = (
                output_ptr + (out_tok_base + head_i64 * output_stride_head)[:, None]
            )

            x0 = tl.load(in_row + r_offs[None, :], mask=mask_2d, other=0.0).to(
                tl.float32
            )
            x1 = tl.load(
                in_row + (half_rope + r_offs)[None, :], mask=mask_2d, other=0.0
            ).to(tl.float32)
            sq = tl.sum(x0 * x0, axis=1) + tl.sum(x1 * x1, axis=1)
            if HAS_TAIL:
                if EXACT_TAIL:
                    t_mask_2d = mask_2d
                else:
                    t_mask_2d = mask_2d & tail_mask[None, :]
                xt = tl.load(
                    in_row + (rope_dim + tail_offs)[None, :], mask=t_mask_2d, other=0.0
                ).to(tl.float32)
                sq += tl.sum(xt * xt, axis=1)

            rstd = tl.rsqrt(sq / head_dim + eps)[:, None]
            n0 = (x0 * rstd * w0[None, :]).to(tl.bfloat16)
            n1 = (x1 * rstd * w1[None, :]).to(tl.bfloat16)
            rot0 = ((n0 * cos).to(tl.bfloat16) - (n1 * sin).to(tl.bfloat16)).to(
                tl.bfloat16
            )
            rot1 = ((n1 * cos).to(tl.bfloat16) + (n0 * sin).to(tl.bfloat16)).to(
                tl.bfloat16
            )

            tl.store(out_row + r_offs[None, :], rot0, mask=mask_2d)
            tl.store(out_row + (half_rope + r_offs)[None, :], rot1, mask=mask_2d)
            if HAS_TAIL:
                nt = (xt * rstd * wt[None, :]).to(tl.bfloat16)
                tl.store(out_row + (rope_dim + tail_offs)[None, :], nt, mask=t_mask_2d)


def _select_max_block_t(
    rope_dim: int, tail_block: int, has_mrope: bool, cos_sin_dtype: torch.dtype
) -> int:
    """Cap BLOCK_T so multibuffered UB footprint stays within 192 KiB across all
    (rope_dim, tail_block, cos_sin_dtype) combinations.
    """
    half_rope = rope_dim // 2
    wide_tile = half_rope > 32 or tail_block > 64
    fp32_mrope = has_mrope and cos_sin_dtype == torch.float32
    if wide_tile and fp32_mrope:
        return 16
    if wide_tile or fp32_mrope:
        return 32
    return _MAX_BLOCK_T


def qsa_rmsnorm_mrope(
    tensor: torch.Tensor,
    weight: torch.Tensor,
    cos_sin: torch.Tensor,
    eps: float,
    mrope_section: list[int],
    rope_dim: int,
    positions=None,
) -> torch.Tensor:
    if (
        tensor.stride(-1) != 1
        or weight.ndim != 1
        or weight.shape[0] != tensor.shape[-1]
    ):
        raise ValueError(
            "QSA norm+RoPE requires contiguous head rows and matching weight"
        )
    if cos_sin.ndim not in (2, 3) or cos_sin.shape[-1] != rope_dim:
        raise ValueError("QSA norm+RoPE received an invalid rotary cache view")
    if positions is None and cos_sin.shape[-2] != tensor.shape[0]:
        raise ValueError("QSA norm+RoPE token and rotary rows must match")

    if weight.stride(0) != 1 or cos_sin.stride(-1) != 1:
        raise ValueError("weight and rotary values must have unit last stride")
    if cos_sin.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("rotary values must be BF16 or FP32")
    if tensor.device != weight.device or tensor.device != cos_sin.device:
        raise ValueError("input, weight and rotary values must share a device")
    if positions is not None and (
        positions.device != tensor.device
        or positions.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("positions must be integer indices on the input device")
    has_mrope = positions is not None or cos_sin.ndim == 3
    if has_mrope and len(mrope_section) != 3:
        raise ValueError("MRoPE requires three sections")
    if positions is not None:
        if (
            positions.shape != (3, tensor.shape[0])
            or cos_sin.ndim != 2
            or cos_sin.stride(-1) != 1
        ):
            raise ValueError("invalid raw MRoPE lookup")
        cos_sin_stride_axis = 0
    elif has_mrope:
        if cos_sin.shape[0] != 3 or len(mrope_section) != 3:
            raise ValueError("QSA MRoPE requires three position axes and sections")
        cos_sin_stride_axis = cos_sin.stride(0)
    else:
        cos_sin_stride_axis = 0

    output = torch.empty_like(tensor)
    num_tokens, num_heads, head_dim = tensor.shape
    if not num_tokens or not num_heads:
        return output

    _, num_vectorcore = get_device_properties()
    max_progs = max(1, min(num_vectorcore, _MAX_GRID_DIM))

    tail_dim = head_dim - rope_dim
    has_tail = tail_dim > 0
    tail_block = triton.next_power_of_2(tail_dim) if has_tail else 1
    exact_tail = (tail_dim == tail_block) if has_tail else True
    eps_f = float(eps)
    sec_h = int(mrope_section[1]) if has_mrope else 0
    sec_w = int(mrope_section[2]) if has_mrope else 0

    if positions is not None or num_tokens <= max_progs:
        single_head = num_heads == 1
        block_h = (
            1 if single_head else min(triton.next_power_of_2(num_heads), _MAX_BLOCK_H)
        )
        exact_h = num_heads % block_h == 0
        num_progs = min(num_tokens, max_progs)
        _qsa_rmsnorm_mrope_token_kernel[(num_progs,)](
            tensor,
            weight,
            cos_sin,
            positions if positions is not None else cos_sin,
            output,
            num_tokens,
            num_heads,
            tensor.stride(0),
            tensor.stride(1),
            cos_sin_stride_axis,
            cos_sin.stride(-2),
            output.stride(0),
            output.stride(1),
            positions.stride(0) if positions is not None else 0,
            positions.stride(1) if positions is not None else 0,
            cos_sin.shape[0] if positions is not None else 0,
            eps_f,
            sec_h,
            sec_w,
            lookup_positions=positions is not None,
            head_dim=head_dim,
            rope_dim=rope_dim,
            has_mrope=has_mrope,
            HAS_TAIL=has_tail,
            EXACT_TAIL=exact_tail,
            TAIL_BLOCK=tail_block,
            SINGLE_HEAD=single_head,
            EXACT_H=exact_h,
            BLOCK_H=block_h,
            multibuffer=num_tokens > num_progs,
        )
    else:
        max_block_t = _select_max_block_t(
            rope_dim, tail_block, has_mrope, cos_sin.dtype
        )
        ideal_bt = triton.cdiv(num_tokens, max_progs)
        block_t = min(max_block_t, max(1, triton.next_power_of_2(ideal_bt)))
        num_blocks = triton.cdiv(num_tokens, block_t)
        num_progs = min(num_blocks, max_progs)
        _qsa_rmsnorm_mrope_tiled_kernel[(num_progs,)](
            tensor,
            weight,
            cos_sin,
            output,
            num_tokens,
            num_blocks,
            num_heads,
            tensor.stride(0),
            tensor.stride(1),
            cos_sin_stride_axis,
            cos_sin.stride(-2),
            output.stride(0),
            output.stride(1),
            eps_f,
            sec_h,
            sec_w,
            head_dim=head_dim,
            rope_dim=rope_dim,
            has_mrope=has_mrope,
            HAS_TAIL=has_tail,
            EXACT_TAIL=exact_tail,
            TAIL_BLOCK=tail_block,
            BLOCK_T=block_t,
            multibuffer=num_blocks > num_progs,
        )
    return output
