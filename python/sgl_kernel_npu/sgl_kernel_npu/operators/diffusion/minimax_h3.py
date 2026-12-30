# SPDX-License-Identifier: Apache-2.0
"""Public Ascend 950 (arch35) TileLang MiniMax-H3 DiT & VAE diffusion operators."""

from __future__ import annotations

import math

import torch

from ..utils.generation import Generation, get_hardware
from ..utils.registry import get_impl_by_name, register_impl, register_operator
from ..utils.tilelang_utils import tilelang_available

_dit_tl_mod = None
_vae_tl_mod = None
_native_mod = None


def _get_dit_tl():
    global _dit_tl_mod
    if _dit_tl_mod is None:
        from ...implementation.tilelang.diffusion.minimax_h3 import dit_kernels

        _dit_tl_mod = dit_kernels
    return _dit_tl_mod


def _get_vae_tl():
    global _vae_tl_mod
    if _vae_tl_mod is None:
        from ...implementation.tilelang.diffusion.minimax_h3 import vae_kernels

        _vae_tl_mod = vae_kernels
    return _vae_tl_mod


def _try_get_dit_tl():
    """Lazily verify that the DiT TileLang backend can import and initialize."""
    if not tilelang_available():
        return None
    try:
        mod = _get_dit_tl()
    except Exception:
        return None
    if not mod.is_tilelang_ascend_available():
        return None
    return mod


def _try_get_vae_tl():
    """Lazily verify that the VAE TileLang backend can import and initialize."""
    if not tilelang_available():
        return None
    try:
        mod = _get_vae_tl()
    except Exception:
        return None
    if not mod.is_tilelang_ascend_available():
        return None
    return mod


def _require_dit_tl():
    mod = _get_dit_tl()
    if not mod.is_tilelang_ascend_available():
        raise RuntimeError(
            "TileLang-Ascend DiT backend is unavailable (tilelang failed to import)."
        )
    return mod


def _require_vae_tl():
    mod = _get_vae_tl()
    if not mod.is_tilelang_ascend_available():
        raise RuntimeError(
            "TileLang-Ascend VAE backend is unavailable (tilelang failed to import)."
        )
    return mod


def _get_native():
    global _native_mod
    if _native_mod is None:
        from ...implementation.torch_native.diffusion import minimax_h3 as native

        _native_mod = native
    return _native_mod


def is_minimax_h3_tilelang_available() -> bool:
    """Return True when running on Ascend arch35 with TileLang-Ascend ready."""
    try:
        if get_hardware().generation is not Generation.ARCH35:
            return False
    except Exception:
        return False
    return tilelang_available()


# ===========================================================================
# Helper lookup-table builders & eager precompilation entrypoints
# ===========================================================================
def build_permuted_hadamard_and_shuf(
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build 128x128 normalized Hadamard matrix and 96/128 NeoX RoPE shuffle tables."""
    t0 = torch.zeros(64, dtype=torch.int64)
    t0[:16] = torch.arange(48, 64)
    t1 = torch.zeros(64, dtype=torch.int64)
    t1[16:48] = torch.arange(0, 32)
    t2 = torch.zeros(64, dtype=torch.int64)
    t2[48:64] = torch.arange(32, 48)
    shuf = (
        torch.stack([t0, t1, t2], dim=0).to(torch.uint32).to(device=device).contiguous()
    )
    hadamard = torch.tensor([[1.0]], dtype=torch.float32)
    for _ in range(7):
        hadamard = torch.cat(
            [
                torch.cat([hadamard, hadamard], dim=1),
                torch.cat([hadamard, -hadamard], dim=1),
            ],
            dim=0,
        )
    hadamard = (
        (hadamard / math.sqrt(128.0))
        .to(device=device, dtype=torch.bfloat16)
        .contiguous()
    )
    return hadamard, shuf


def build_vae_rope_shuf(device: torch.device) -> torch.Tensor:
    """Build [64] uint32 shuffle table for 48/64 NeoX RoPE."""
    idx = torch.arange(64, dtype=torch.int64)
    idx[:24] = torch.arange(24, 48)
    idx[24:48] = torch.arange(0, 24)
    return idx.to(torch.uint32).to(device=device).contiguous()


def build_vae_cos_sin_64(
    cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert shared VideoVAE RoPE ``(cos, sin)`` into ``[S, 64]`` FP32 tables.

    Accepts ``[1, S, 1, 48]``, ``[S, 1, 48]``, ``[S, 48]``, or a batched
    ``[B, S, 1, 48]`` tensor whose batch entries share an identical table
    (either broadcast with ``stride(0) == 0`` or value-identical across batch).
    Raises ``ValueError`` if batched samples carry distinct RoPE tables.
    """
    if cos.shape != sin.shape:
        raise ValueError(
            f"cos and sin must have the same shape, got {tuple(cos.shape)} vs {tuple(sin.shape)}"
        )
    if cos.ndim == 4:
        if cos.shape[2] != 1 or cos.shape[3] < 24:
            raise ValueError(
                f"Expected cos/sin shape [B, S, 1, >=24], got {tuple(cos.shape)}"
            )
        if cos.shape[0] > 1:
            if (
                cos.stride(0) != 0
                and not torch.equal(cos[1:], cos[:1].expand_as(cos[1:]))
            ) or (
                sin.stride(0) != 0
                and not torch.equal(sin[1:], sin[:1].expand_as(sin[1:]))
            ):
                raise ValueError(
                    "build_vae_cos_sin_64 requires a shared RoPE table across the batch "
                    "(shape [1, S, 1, 48] or identical per-batch entries)."
                )
        c24 = cos[0, :, 0, :24].to(torch.float16).float()
        s24 = sin[0, :, 0, :24].to(torch.float16).float()
    elif cos.ndim == 3 and cos.shape[1] == 1 and cos.shape[2] >= 24:
        c24 = cos[:, 0, :24].to(torch.float16).float()
        s24 = sin[:, 0, :24].to(torch.float16).float()
    elif cos.ndim == 2 and cos.shape[1] >= 24:
        c24 = cos[:, :24].to(torch.float16).float()
        s24 = sin[:, :24].to(torch.float16).float()
    else:
        raise ValueError(
            f"Unsupported VideoVAE RoPE shape {tuple(cos.shape)}; expected "
            "[1, S, 1, 48], shared [B, S, 1, 48], [S, 1, 48], or [S, 48]."
        )
    seq_len = c24.shape[0]
    ones16 = torch.ones((seq_len, 16), device=c24.device, dtype=torch.float32)
    zeros16 = torch.zeros((seq_len, 16), device=c24.device, dtype=torch.float32)
    cos64 = torch.cat((c24, c24, ones16), dim=-1).contiguous()
    sin64 = torch.cat((-s24, s24, zeros16), dim=-1).contiguous()
    return cos64, sin64


def build_shift_tables_6(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Build [6, 64] uint32 shift shuffle tables for 6-tap polyphase FIR."""
    sh_a = torch.zeros((6, 64), dtype=torch.int64)
    sh_b = torch.zeros((6, 64), dtype=torch.int64)
    for idx, k in enumerate(range(1, 7)):
        sh_a[idx, : 64 - k] = torch.arange(k, 64)
        sh_b[idx, 64 - k :] = torch.arange(0, k)
    return (
        sh_a.to(torch.uint32).to(device=device).contiguous(),
        sh_b.to(torch.uint32).to(device=device).contiguous(),
    )


def build_polyphase_weights(
    filt_12: torch.Tensor, device: torch.device
) -> torch.Tensor:
    """Pack ``UpSample1d.filter`` [1, 1, 12] into [16] FP32 even/odd polyphase weights."""
    f = filt_12.detach().to(device=device, dtype=torch.float32).reshape(12)
    w = torch.zeros(16, device=device, dtype=torch.float32)
    w[0:6] = 2.0 * torch.flip(f[1::2], dims=[0])
    w[8:14] = 2.0 * torch.flip(f[0::2], dims=[0])
    return w.contiguous()


def precompile_minimax_h3_dit_kernels(
    hidden_size: int = 5376,
    num_heads: int = 56,
    ffn_hidden: int = 14336,
    chunk_sizes: tuple[int, ...] = (8, 14),
) -> None:
    """Eagerly compile all arch35 TileLang MiniMax-H3 DiT kernels."""
    if not is_minimax_h3_tilelang_available():
        return
    tl_mod = _try_get_dit_tl()
    if tl_mod is None:
        return
    tl_mod.precompile_dit_kernels(
        hidden_size=hidden_size,
        num_heads=num_heads,
        ffn_hidden=ffn_hidden,
        chunk_sizes=chunk_sizes,
    )


def precompile_minimax_h3_video_vae_kernels(
    hidden_size: int = 2048, heads: int = 32, head_dim: int = 64
) -> None:
    """Eagerly compile all arch35 TileLang MiniMax-H3 VideoVAE kernels."""
    if not is_minimax_h3_tilelang_available():
        return
    tl_mod = _try_get_vae_tl()
    if tl_mod is None:
        return
    tl_mod.precompile_video_vae_kernels(
        hidden_size=hidden_size, heads=heads, head_dim=head_dim
    )


def precompile_minimax_h3_audio_vae_kernels(bt: int = 512) -> None:
    """Eagerly compile all arch35 TileLang MiniMax-H3 AudioVAE kernels."""
    if not is_minimax_h3_tilelang_available():
        return
    tl_mod = _try_get_vae_tl()
    if tl_mod is None:
        return
    tl_mod.precompile_audio_vae_kernels(bt=bt)


# ===========================================================================
# Registered DiT operators (arch35 TileLang + torch_native reference)
# ===========================================================================
def _register_dit_op(
    op_suffix: str,
    fn_name: str,
    *,
    arch35_only: bool = False,
    min_t_real_from_args=None,
):
    op_name = f"diffusion.minimax_h3.{op_suffix}"
    native_gens = {Generation.ARCH35} if arch35_only else None

    @register_impl(op_name, "tilelang", supported_generations={Generation.ARCH35})
    def _tl_impl(*args, **kwargs):
        return getattr(_require_dit_tl(), fn_name)(*args, **kwargs)

    @register_impl(op_name, "torch_native", supported_generations=native_gens)
    def _native_impl(*args, **kwargs):
        return getattr(_get_native(), fn_name)(*args, **kwargs)

    @register_impl(op_name, "auto", supported_generations={Generation.ARCH35})
    def _auto_arch35(*args, **kwargs):
        if min_t_real_from_args is not None:
            t_real, min_t = min_t_real_from_args(args, kwargs)
            if 0 < t_real < min_t:
                return getattr(_get_native(), fn_name)(*args, **kwargs)
        tl_mod = _try_get_dit_tl()
        if tl_mod is not None:
            return getattr(tl_mod, fn_name)(*args, **kwargs)
        return getattr(_get_native(), fn_name)(*args, **kwargs)

    if not arch35_only:

        @register_impl(op_name, "auto", supported_generations={Generation.ARCH22})
        def _auto_arch22(*args, **kwargs):
            return getattr(_get_native(), fn_name)(*args, **kwargs)

    return op_name


def _register_vae_op(op_suffix: str, fn_name: str):
    op_name = f"diffusion.minimax_h3.{op_suffix}"

    @register_impl(op_name, "tilelang", supported_generations={Generation.ARCH35})
    def _tl_impl(*args, **kwargs):
        return getattr(_require_vae_tl(), fn_name)(*args, **kwargs)

    @register_impl(op_name, "torch_native")
    def _native_impl(*args, **kwargs):
        return getattr(_get_native(), fn_name)(*args, **kwargs)

    @register_impl(op_name, "auto", supported_generations={Generation.ARCH35})
    def _auto_arch35(*args, **kwargs):
        tl_mod = _try_get_vae_tl()
        if tl_mod is not None:
            return getattr(tl_mod, fn_name)(*args, **kwargs)
        return getattr(_get_native(), fn_name)(*args, **kwargs)

    @register_impl(op_name, "auto", supported_generations={Generation.ARCH22})
    def _auto_arch22(*args, **kwargs):
        return getattr(_get_native(), fn_name)(*args, **kwargs)

    return op_name


def _cv_qk_min_tokens(args, kwargs) -> tuple[int, int]:
    t_real = int(kwargs["t_real"] if "t_real" in kwargs else args[11])
    chunk_h = int(kwargs["chunk_h"])
    return t_real, 32 if chunk_h == 8 else 16


def _fa_post_min_tokens(args, kwargs) -> tuple[int, int]:
    t_real = int(kwargs["t_real"] if "t_real" in kwargs else args[5])
    chunk_h = int(kwargs["chunk_h"])
    return t_real, 32 if chunk_h == 8 else 16


_OP_RMSNORM_ADALN = _register_dit_op(
    "rmsnorm_indexed_adaln_mxfp8", "rmsnorm_indexed_adaln_mxfp8", arch35_only=True
)
_OP_GATE_RMSNORM_ADALN = _register_dit_op(
    "indexed_gate_rmsnorm_adaln_mxfp8",
    "indexed_gate_rmsnorm_adaln_mxfp8",
    arch35_only=True,
)
_OP_GATE_ADD = _register_dit_op("indexed_gate_add", "indexed_gate_add")
_OP_CV_QK = _register_dit_op(
    "cv_qk_interleaved_mxfp8",
    "cv_qk_interleaved_mxfp8",
    arch35_only=True,
    min_t_real_from_args=_cv_qk_min_tokens,
)
_OP_V_CHUNKED = _register_dit_op("v_chunked_mxfp8", "v_chunked_mxfp8", arch35_only=True)
_OP_SWIGLU = _register_dit_op("swiglu_mxfp8", "swiglu_mxfp8", arch35_only=True)
_OP_FA_POST = _register_dit_op(
    "fa_chunk_to_mxfp8",
    "fa_chunk_to_mxfp8",
    arch35_only=True,
    min_t_real_from_args=_fa_post_min_tokens,
)
_OP_ADALN_UNPACK = _register_dit_op("adaln_unpack", "adaln_unpack")
_OP_FINAL_NORM = _register_dit_op("final_norm_adaln_f32", "final_norm_adaln_f32")

_OP_VAE_NORM = _register_vae_op("vae_rmsnorm_f32_to_f16", "vae_rmsnorm_f32_to_f16")
_OP_VAE_SCALE_NORM = _register_vae_op(
    "vae_scale_add_rmsnorm_f32_f16", "vae_scale_add_rmsnorm_f32_f16"
)
_OP_VAE_SCALE_ADD = _register_vae_op("vae_scale_add_f32_f16", "vae_scale_add_f32_f16")
_OP_VAE_QKV_ROPE = _register_vae_op(
    "vae_qkv_qknorm_rope_bsnd", "vae_qkv_qknorm_rope_bsnd"
)
_OP_AUDIO_UP1D = _register_vae_op("audio_upsample1d_k12_s2", "audio_upsample1d_k12_s2")


@register_operator(_OP_RMSNORM_ADALN)
def rmsnorm_indexed_adaln_mxfp8(
    x: torch.Tensor,
    shift: torch.Tensor,
    w_scale: torch.Tensor,
    indices: torch.Tensor,
    q_out: torch.Tensor,
    sc_out: torch.Tensor,
    eps: float,
    *,
    impl: str = "auto",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused RMSNorm + indexed AdaLN + ceiling-MXFP8 quantization."""
    return get_impl_by_name(_OP_RMSNORM_ADALN, impl)(
        x, shift, w_scale, indices, q_out, sc_out, eps
    )


@register_operator(_OP_GATE_RMSNORM_ADALN)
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
    *,
    impl: str = "auto",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused gated residual add (BF16-exact RMS) + RMSNorm + AdaLN + ceiling-MXFP8."""
    return get_impl_by_name(_OP_GATE_RMSNORM_ADALN, impl)(
        res_in, update, gate, shift, w_scale, indices, res_out, q_out, sc_out, eps
    )


@register_operator(_OP_GATE_ADD)
def indexed_gate_add(
    res_in: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
    indices: torch.Tensor,
    res_out: torch.Tensor,
    *,
    impl: str = "auto",
) -> torch.Tensor:
    """Indexed BF16 gated residual add."""
    return get_impl_by_name(_OP_GATE_ADD, impl)(res_in, update, gate, indices, res_out)


@register_operator(_OP_CV_QK)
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
    impl: str = "auto",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-launch Cube+Vector Q/K RMSNorm + 96/128 NeoX RoPE + Hadamard-128 + MXFP8."""
    return get_impl_by_name(_OP_CV_QK, impl)(
        qkv,
        qw,
        kw,
        h_rot,
        cos_half,
        sin_half,
        shuf_tabs,
        q_fp8,
        q_sc,
        k_fp8,
        k_sc,
        t_real,
        eps,
        chunk_h=chunk_h,
        num_heads=num_heads,
    )


@register_operator(_OP_V_CHUNKED)
def v_chunked_mxfp8(
    qkv: torch.Tensor,
    v_fp8: torch.Tensor,
    v_sc: torch.Tensor,
    t_real: int,
    *,
    chunk_h: int,
    num_heads: int = 56,
    impl: str = "auto",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Head-chunked axis=0 V ceiling-MXFP8 with built-in tail-row zeroing."""
    return get_impl_by_name(_OP_V_CHUNKED, impl)(
        qkv, v_fp8, v_sc, t_real, chunk_h=chunk_h, num_heads=num_heads
    )


@register_operator(_OP_SWIGLU)
def swiglu_mxfp8(
    x: torch.Tensor,
    q_out: torch.Tensor,
    sc_out: torch.Tensor,
    *,
    impl: str = "auto",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Overflow-safe SwiGLU + ceiling-MXFP8 quantization."""
    return get_impl_by_name(_OP_SWIGLU, impl)(x, q_out, sc_out)


@register_operator(_OP_FA_POST)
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
    impl: str = "auto",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Head-chunked FA output -> out_proj ceiling-MXFP8 scatter."""
    return get_impl_by_name(_OP_FA_POST, impl)(
        chunk_out,
        q_out,
        sc_out,
        col_off,
        sc_off,
        t_real,
        chunk_h=chunk_h,
        total_h=total_h,
    )


@register_operator(_OP_ADALN_UNPACK)
def adaln_unpack(
    raw: torch.Tensor,
    w12: torch.Tensor,
    sg_out: torch.Tensor,
    ws_out: torch.Tensor,
    *,
    impl: str = "auto",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused AdaLN unpack and ``(1 + scale) * norm_weight``."""
    return get_impl_by_name(_OP_ADALN_UNPACK, impl)(raw, w12, sg_out, ws_out)


@register_operator(_OP_FINAL_NORM)
def final_norm_adaln_f32(
    x: torch.Tensor,
    shift: torch.Tensor,
    w_scale: torch.Tensor,
    indices: torch.Tensor,
    out_f32: torch.Tensor,
    eps: float,
    *,
    impl: str = "auto",
) -> torch.Tensor:
    """Fused FinalLayer RMSNorm + indexed AdaLN + FP32 cast."""
    return get_impl_by_name(_OP_FINAL_NORM, impl)(
        x, shift, w_scale, indices, out_f32, eps
    )


@register_operator(_OP_VAE_NORM)
def vae_rmsnorm_f32_to_f16(
    x: torch.Tensor,
    w: torch.Tensor,
    y_out: torch.Tensor,
    eps: float,
    *,
    impl: str = "auto",
) -> torch.Tensor:
    """VideoVAE FP32 RMSNorm -> FP16."""
    return get_impl_by_name(_OP_VAE_NORM, impl)(x, w, y_out, eps)


@register_operator(_OP_VAE_SCALE_NORM)
def vae_scale_add_rmsnorm_f32_f16(
    res: torch.Tensor,
    upd: torch.Tensor,
    scale: torch.Tensor,
    norm_w: torch.Tensor,
    res_out: torch.Tensor,
    y_out: torch.Tensor,
    eps: float,
    *,
    impl: str = "auto",
) -> tuple[torch.Tensor, torch.Tensor]:
    """VideoVAE in-place FP32 scaled residual add + FP32 RMSNorm -> FP16."""
    return get_impl_by_name(_OP_VAE_SCALE_NORM, impl)(
        res, upd, scale, norm_w, res_out, y_out, eps
    )


@register_operator(_OP_VAE_SCALE_ADD)
def vae_scale_add_f32_f16(
    res: torch.Tensor,
    upd: torch.Tensor,
    scale: torch.Tensor,
    res_out: torch.Tensor,
    *,
    impl: str = "auto",
) -> torch.Tensor:
    """VideoVAE FP32 scaled residual add with FP16 update."""
    return get_impl_by_name(_OP_VAE_SCALE_ADD, impl)(res, upd, scale, res_out)


@register_operator(_OP_VAE_QKV_ROPE)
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
    *,
    impl: str = "auto",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """VideoVAE packed QKV -> FP32 QK-Norm + 48/64 NeoX RoPE -> contiguous BSND."""
    return get_impl_by_name(_OP_VAE_QKV_ROPE, impl)(
        qkv, cos64, sin64, shuf, q_out, k_out, v_out, seq_len, eps
    )


@register_operator(_OP_AUDIO_UP1D)
def audio_upsample1d_k12_s2(
    xp: torch.Tensor,
    w_eo: torch.Tensor,
    sh_a: torch.Tensor,
    sh_b: torch.Tensor,
    y_out: torch.Tensor,
    l_blk: int,
    *,
    bt: int = 512,
    impl: str = "auto",
) -> torch.Tensor:
    """AudioVAE BigVGAN UpSample1d(ratio=2, k=12) exact 6-tap polyphase FIR."""
    return get_impl_by_name(_OP_AUDIO_UP1D, impl)(
        xp, w_eo, sh_a, sh_b, y_out, l_blk, bt=bt
    )


__all__ = [
    "adaln_unpack",
    "audio_upsample1d_k12_s2",
    "build_permuted_hadamard_and_shuf",
    "build_polyphase_weights",
    "build_shift_tables_6",
    "build_vae_cos_sin_64",
    "build_vae_rope_shuf",
    "cv_qk_interleaved_mxfp8",
    "fa_chunk_to_mxfp8",
    "final_norm_adaln_f32",
    "indexed_gate_add",
    "indexed_gate_rmsnorm_adaln_mxfp8",
    "is_minimax_h3_tilelang_available",
    "precompile_minimax_h3_audio_vae_kernels",
    "precompile_minimax_h3_dit_kernels",
    "precompile_minimax_h3_video_vae_kernels",
    "rmsnorm_indexed_adaln_mxfp8",
    "swiglu_mxfp8",
    "v_chunked_mxfp8",
    "vae_qkv_qknorm_rope_bsnd",
    "vae_rmsnorm_f32_to_f16",
    "vae_scale_add_f32_f16",
    "vae_scale_add_rmsnorm_f32_f16",
]
