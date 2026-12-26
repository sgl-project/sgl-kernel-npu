# SPDX-License-Identifier: Apache-2.0
"""PyTorch reference implementations for MiniMax-H3 DiT and VAE operators."""

from __future__ import annotations

import torch
import torch.nn.functional as F

_MXFP8_CEIL_THR = 0x03E00001


def _ceil_mxfp8_quant_rowwise(
    x_f32: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference Zero-NaN ceiling-scale MXFP8 quantization along the last dim."""
    orig_shape = x_f32.shape
    blocks = x_f32.reshape(*orig_shape[:-1], orig_shape[-1] // 32, 32)
    amax = blocks.abs().amax(dim=-1)
    bits = amax.view(torch.int32)
    sb = (torch.clamp(bits, min=_MXFP8_CEIL_THR) - _MXFP8_CEIL_THR) >> 23
    inv = ((254 - sb) << 23).view(torch.float32)
    scaled = blocks * inv.unsqueeze(-1)
    q_u8 = scaled.to(torch.float8_e4m3fn).view(torch.uint8).reshape(orig_shape)
    sc_u8 = sb.to(torch.uint8)
    return q_u8, sc_u8


def rmsnorm_indexed_adaln_mxfp8(
    x: torch.Tensor,
    shift: torch.Tensor,
    w_scale: torch.Tensor,
    indices: torch.Tensor,
    q_out: torch.Tensor,
    sc_out: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    xf = x.float()
    idx = indices.long()
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    ym = xf * rstd * w_scale[idx].float() + shift[idx].float()
    q_u8, sc_u8 = _ceil_mxfp8_quant_rowwise(ym)
    q_out.view(torch.uint8).copy_(q_u8)
    sc_out.copy_(sc_u8)
    return q_out, sc_out


def indexed_gate_rmsnorm_adaln_mxfp8(
    res_in: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
    shift: torch.Tensor,
    w_scale: torch.Tensor,
    indices: torch.Tensor,
    res_out: torch.Tensor,
    q_out: torch.Tensor,
    sc_out: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    idx = indices.long()
    res_bf16 = (res_in.float() + gate[idx].float() * update.float()).to(torch.bfloat16)
    res_out.copy_(res_bf16)
    rmsnorm_indexed_adaln_mxfp8(res_bf16, shift, w_scale, indices, q_out, sc_out, eps)
    return res_out, q_out, sc_out


def indexed_gate_add(
    res_in: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
    indices: torch.Tensor,
    res_out: torch.Tensor,
) -> torch.Tensor:
    idx = indices.long()
    res_bf16 = (res_in.float() + gate[idx].float() * update.float()).to(torch.bfloat16)
    res_out.copy_(res_bf16)
    return res_out


def cv_qk_interleaved_mxfp8(
    qkv: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    h_rot: torch.Tensor,
    cos_half: torch.Tensor,
    sin_half: torch.Tensor,
    shuf_tabs: torch.Tensor,
    q_fp8: torch.Tensor,
    q_sc: torch.Tensor,
    k_fp8: torch.Tensor,
    k_sc: torch.Tensor,
    t_real: int,
    eps: float,
    *,
    chunk_h: int,
    num_heads: int = 56,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    del shuf_tabs
    if t_real < 0:
        raise ValueError(f"t_real must be non-negative, got {t_real}")
    if t_real == 0:
        return q_fp8, q_sc, k_fp8, k_sc
    part = num_heads * 128
    num_chunks = num_heads // chunk_h
    cos48 = cos_half[:t_real, :48].float().unsqueeze(1)
    sin48 = sin_half[:t_real, :48].float().unsqueeze(1)
    h_f32 = h_rot.float()

    for is_k, (col0, w, out_q, out_s) in enumerate(
        ((0, qw, q_fp8, q_sc), (part, kw, k_fp8, k_sc))
    ):
        del is_k
        x = qkv[:t_real, col0 : col0 + part].reshape(t_real, num_heads, 128).float()
        rstd = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + float(eps))
        y = x * rstd * w.float()
        x1, x2, pass_part = y[..., :48], y[..., 48:96], y[..., 96:]
        r0 = x1 * cos48 - x2 * sin48
        r1 = x2 * cos48 + x1 * sin48
        rope = torch.cat((r0, pass_part[..., 16:], r1, pass_part[..., :16]), dim=-1)
        rot = torch.matmul(rope.to(torch.bfloat16).float(), h_f32.transpose(0, 1))
        rot_c = rot.reshape(t_real, num_chunks, chunk_h * 128).transpose(0, 1)
        q_u8, sc_u8 = _ceil_mxfp8_quant_rowwise(rot_c)
        out_q.view(torch.uint8).copy_(q_u8)
        out_s.copy_(sc_u8)
    return q_fp8, q_sc, k_fp8, k_sc


def v_chunked_mxfp8(
    qkv: torch.Tensor,
    v_fp8: torch.Tensor,
    v_sc: torch.Tensor,
    t_real: int,
    *,
    chunk_h: int,
    num_heads: int = 56,
) -> tuple[torch.Tensor, torch.Tensor]:
    if t_real < 0:
        raise ValueError(f"t_real must be non-negative, got {t_real}")
    if t_real == 0:
        return v_fp8, v_sc
    num_chunks = num_heads // chunk_h
    t_blk64 = (t_real + 63) // 64
    t_pad = t_blk64 * 64
    v = qkv[:t_pad, num_heads * 2 : num_heads * 3, :].float().clone()
    if t_real < t_pad:
        v[t_real:].zero_()
    v_c = v.reshape(t_blk64, 2, 32, num_chunks, chunk_h, 128)
    amax = v_c.abs().amax(dim=2)  # [t_blk64, 2, num_chunks, chunk_h, 128]
    bits = amax.view(torch.int32)
    sb = (torch.clamp(bits, min=_MXFP8_CEIL_THR) - _MXFP8_CEIL_THR) >> 23
    inv = ((254 - sb) << 23).view(torch.float32)
    q = (v_c * inv.unsqueeze(2)).to(torch.float8_e4m3fn).view(torch.uint8)
    q = q.reshape(t_pad, num_chunks, chunk_h, 128).permute(1, 0, 2, 3)
    sc = sb.to(torch.uint8).permute(2, 0, 3, 4, 1)  # [C, t_blk64, chunk_h, 128, 2]
    v_fp8[:, :t_pad].view(torch.uint8).copy_(q)
    v_sc[:, :t_blk64].copy_(sc)
    return v_fp8, v_sc


def swiglu_mxfp8(
    x: torch.Tensor,
    q_out: torch.Tensor,
    sc_out: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    g, u = x.float().chunk(2, dim=-1)
    y = F.silu(g) * u
    q_u8, sc_u8 = _ceil_mxfp8_quant_rowwise(y)
    q_out.view(torch.uint8).copy_(q_u8)
    sc_out.copy_(sc_u8)
    return q_out, sc_out


def fa_chunk_to_mxfp8(
    chunk_out: torch.Tensor,
    q_out: torch.Tensor,
    sc_out: torch.Tensor,
    col_off: int,
    sc_off: int,
    t_real: int,
    *,
    chunk_h: int,
    total_h: int = 56,
) -> tuple[torch.Tensor, torch.Tensor]:
    del total_h
    if t_real < 0:
        raise ValueError(f"t_real must be non-negative, got {t_real}")
    if t_real == 0:
        return q_out, sc_out
    d_chunk = chunk_h * 128
    ng_chunk = d_chunk // 32
    q_u8, sc_u8 = _ceil_mxfp8_quant_rowwise(chunk_out[:t_real].float())
    q_out[:t_real, col_off : col_off + d_chunk].view(torch.uint8).copy_(q_u8)
    sc_out[:t_real, sc_off : sc_off + ng_chunk].copy_(sc_u8)
    return q_out, sc_out


def adaln_unpack(
    raw: torch.Tensor,
    w12: torch.Tensor,
    sg_out: torch.Tensor,
    ws_out: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    sg_out[0].copy_(raw[:, 0, :])
    sg_out[1].copy_(raw[:, 2, :])
    sg_out[2].copy_(raw[:, 3, :])
    sg_out[3].copy_(raw[:, 5, :])
    ws_out[0].copy_((1.0 + raw[:, 1, :].float()) * w12[0].float().unsqueeze(0))
    ws_out[1].copy_((1.0 + raw[:, 4, :].float()) * w12[1].float().unsqueeze(0))
    return sg_out, ws_out


def final_norm_adaln_f32(
    x: torch.Tensor,
    shift: torch.Tensor,
    w_scale: torch.Tensor,
    indices: torch.Tensor,
    out_f32: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    xf = x.float()
    idx = indices.long()
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    ym = (xf * rstd * w_scale[idx].float() + shift[idx].float()).to(torch.bfloat16)
    out_f32.copy_(ym.float())
    return out_f32


def vae_rmsnorm_f32_to_f16(
    x: torch.Tensor,
    w: torch.Tensor,
    y_out: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    y = F.rms_norm(x.float(), (x.shape[-1],), w.float(), float(eps)).to(torch.float16)
    y_out.copy_(y)
    return y_out


def vae_scale_add_rmsnorm_f32_f16(
    res: torch.Tensor,
    upd: torch.Tensor,
    scale: torch.Tensor,
    norm_w: torch.Tensor,
    res_out: torch.Tensor,
    y_out: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    new_res = res.float() + upd.float() * scale.float()
    res_out.copy_(new_res)
    y = F.rms_norm(new_res, (res.shape[-1],), norm_w.float(), float(eps)).to(
        torch.float16
    )
    y_out.copy_(y)
    return res_out, y_out


def vae_scale_add_f32_f16(
    res: torch.Tensor,
    upd: torch.Tensor,
    scale: torch.Tensor,
    res_out: torch.Tensor,
) -> torch.Tensor:
    res_out.copy_(res.float() + upd.float() * scale.float())
    return res_out


def vae_qkv_qknorm_rope_bsnd(
    qkv: torch.Tensor,
    cos64: torch.Tensor,
    sin64: torch.Tensor,
    shuf: torch.Tensor,
    q_out: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
    seq_len: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m_val = qkv.shape[0]
    q, k, v = qkv.chunk(3, dim=-1)
    q = F.rms_norm(q.float(), (64,), None, float(eps)).to(torch.float16).float()
    k = F.rms_norm(k.float(), (64,), None, float(eps)).to(torch.float16).float()
    s_idx = torch.arange(m_val, device=qkv.device) % seq_len
    cv = cos64[s_idx].unsqueeze(1)
    sv = sin64[s_idx].unsqueeze(1)
    sh = shuf.long()
    q_rot = (q * cv + q[..., sh] * sv).to(torch.float16)
    k_rot = (k * cv + k[..., sh] * sv).to(torch.float16)
    q_out.copy_(q_rot)
    k_out.copy_(k_rot)
    v_out.copy_(v)
    return q_out, k_out, v_out


def audio_upsample1d_k12_s2(
    xp: torch.Tensor,
    w_eo: torch.Tensor,
    sh_a: torch.Tensor,
    sh_b: torch.Tensor,
    y_out: torch.Tensor,
    l_blk: int,
    *,
    bt: int = 512,
) -> torch.Tensor:
    del sh_a, sh_b
    if xp.ndim != 2 or y_out.ndim != 2:
        raise ValueError(
            f"xp and y_out must be 2D tensors, got xp.ndim={xp.ndim}, y_out.ndim={y_out.ndim}"
        )
    if xp.shape[0] != y_out.shape[0]:
        raise ValueError(
            f"xp and y_out row counts must match, got {xp.shape[0]} vs {y_out.shape[0]}"
        )
    if bt <= 0 or bt % 64 != 0:
        raise ValueError(f"bt must be a positive multiple of 64, got {bt}")
    if l_blk < 0:
        raise ValueError(f"l_blk must be non-negative, got {l_blk}")
    length = l_blk * bt
    if l_blk > 0 and xp.shape[1] < length + 6:
        raise ValueError(
            f"xp.shape[1] must be at least l_blk * bt + 6 ({length + 6}), "
            f"got {xp.shape[1]}"
        )
    if y_out.shape[1] < 2 * length:
        raise ValueError(
            f"y_out.shape[1] must be at least 2 * l_blk * bt ({2 * length}), "
            f"got {y_out.shape[1]}"
        )
    if xp.shape[0] == 0 or l_blk == 0:
        return y_out
    we = w_eo[0:6].float()
    wo = w_eo[8:14].float()
    ye = sum(xp[:, q : q + length] * we[q] for q in range(6))
    yo = sum(xp[:, q + 1 : q + 1 + length] * wo[q] for q in range(6))
    y_out[:, 0 : 2 * length : 2].copy_(ye)
    y_out[:, 1 : 2 * length : 2].copy_(yo)
    return y_out
