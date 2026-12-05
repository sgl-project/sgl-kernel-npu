"""Public Ascend 950 (arch35) fused GDN prefill operator (TileLang / Triton / torch_native)."""

from __future__ import annotations

import os
from typing import Optional, Tuple

import torch

from ...utils.generation import Generation
from ...utils.registry import get_impl_by_name, register_impl, register_operator
from ...utils.tilelang_utils import tilelang_available

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float32)
_SUPPORTED_ACTIVATIONS = ("silu", "swish", "sigmoid")
_D = 128

_tilelang_fn = None
_triton_fn = None
_torch_native_fn = None


def build_gdn_prefill_chunk_meta(
    seq_lens_cpu,
    device: torch.device,
    chunk_size: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor, int, int]:
    """Build (chunk_indices [NT, 2], chunk_offsets [B+1], NT, total_valid_tokens) on CPU."""
    pairs = []
    offsets = [0]
    total_valid = 0
    for i_n, raw_len in enumerate(seq_lens_cpu):
        seq_len = int(raw_len)
        total_valid += seq_len
        nt = (seq_len + chunk_size - 1) // chunk_size
        for i_t in range(nt):
            pairs.append((i_n, i_t))
        offsets.append(offsets[-1] + nt)
    nt_total = len(pairs)
    chunk_indices = (
        torch.tensor(pairs, dtype=torch.int32).to(device, non_blocking=True)
        if nt_total > 0
        else torch.empty((0, 2), dtype=torch.int32, device=device)
    )
    chunk_offsets = torch.tensor(offsets, dtype=torch.int32).to(
        device, non_blocking=True
    )
    return chunk_indices, chunk_offsets, nt_total, total_valid


def can_run_fused_gdn_prefill(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    norm_weight: Optional[torch.Tensor] = None,
    activation: str = "silu",
    z_source: Optional[torch.Tensor] = None,
    z_offset: int = 0,
) -> bool:
    """Fast metadata-only check (zero device sync, zero TileLang import) for TileLang fused_gdn_prefill."""
    nk = int(num_k_heads)
    nv = int(num_v_heads)
    if nk <= 0 or nv <= 0 or nv % nk != 0:
        return False
    expected_qkv = (2 * nk + nv) * _D
    if (
        mixed_qkv.device.type != "npu"
        or mixed_qkv.ndim != 2
        or mixed_qkv.dtype != torch.bfloat16
        or not mixed_qkv.is_contiguous()
        or mixed_qkv.shape[-1] < expected_qkv
    ):
        return False
    dev = mixed_qkv.device
    if not (
        a.device == dev
        and b.device == dev
        and A_log.device == dev
        and dt_bias.device == dev
        and ssm_states.device == dev
        and cache_indices.device == dev
        and cu_seqlens.device == dev
    ):
        return False
    if not (
        a.is_contiguous()
        and b.is_contiguous()
        and A_log.is_contiguous()
        and dt_bias.is_contiguous()
        and ssm_states.is_contiguous()
        and cache_indices.is_contiguous()
        and cu_seqlens.is_contiguous()
    ):
        return False
    if not (
        a.dtype in _SUPPORTED_DTYPES
        and b.dtype in _SUPPORTED_DTYPES
        and A_log.dtype in _SUPPORTED_DTYPES
        and dt_bias.dtype in _SUPPORTED_DTYPES
        and ssm_states.dtype in _SUPPORTED_DTYPES
        and cache_indices.dtype == torch.int32
        and cu_seqlens.dtype == torch.int32
    ):
        return False
    if ssm_states.ndim != 4 or ssm_states.shape[1:] != (nv, _D, _D):
        return False
    if norm_weight is not None:
        if (
            norm_weight.device != dev
            or norm_weight.ndim != 1
            or norm_weight.shape[0] != _D
            or norm_weight.dtype not in _SUPPORTED_DTYPES
            or not norm_weight.is_contiguous()
            or str(activation).lower() not in _SUPPORTED_ACTIVATIONS
        ):
            return False
        z_src = z_source if z_source is not None else mixed_qkv
        z_off = int(z_offset) if z_source is not None else expected_qkv
        if (
            z_src.device != dev
            or z_src.ndim != 2
            or z_src.dtype != torch.bfloat16
            or not z_src.is_contiguous()
            or z_src.shape[0] < mixed_qkv.shape[0]
            or z_off < 0
            or z_off + nv * _D > z_src.shape[-1]
        ):
            return False
    return True


def _run_tilelang_impl(
    mixed_qkv,
    a,
    b,
    A_log,
    dt_bias,
    ssm_states,
    cache_indices,
    cu_seqlens,
    chunk_indices,
    chunk_offsets,
    num_k_heads,
    num_v_heads,
    total_valid_tokens,
    ckpt_chunk_idx,
    ckpt_dst_slots,
    norm_weight,
    norm_eps,
    activation,
    z_source,
    z_offset,
):
    global _tilelang_fn
    if _tilelang_fn is None:
        from ....implementation.tilelang.attention.gdn.fused_gdn_prefill import (
            fused_gdn_prefill as tl_fn,
        )

        _tilelang_fn = tl_fn
    return _tilelang_fn(
        mixed_qkv,
        a,
        b,
        A_log,
        dt_bias,
        ssm_states,
        cache_indices,
        cu_seqlens,
        chunk_indices,
        chunk_offsets,
        num_k_heads,
        num_v_heads,
        total_valid_tokens=total_valid_tokens,
        ckpt_chunk_idx=ckpt_chunk_idx,
        ckpt_dst_slots=ckpt_dst_slots,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        activation=activation,
        z_source=z_source,
        z_offset=z_offset,
    )


def _run_triton_impl(
    mixed_qkv,
    a,
    b,
    A_log,
    dt_bias,
    ssm_states,
    cache_indices,
    cu_seqlens,
    chunk_indices,
    chunk_offsets,
    num_k_heads,
    num_v_heads,
    total_valid_tokens,
    ckpt_chunk_idx,
    ckpt_dst_slots,
    norm_weight,
    norm_eps,
    activation,
    z_source,
    z_offset,
):
    if norm_weight is not None:
        raise ValueError(
            "Triton fused_gdn_prefill does not support fused norm_weight; use impl='tilelang' or 'auto'."
        )
    global _triton_fn
    if _triton_fn is None:
        try:
            from ....implementation.triton.attention.gdn.fused_gdn_prefill import (
                fused_gdn_prefill as tr_fn,
            )

            _triton_fn = tr_fn
        except ImportError:
            _triton_fn = False
    if _triton_fn is False:
        return _torch_native_impl(
            mixed_qkv,
            a,
            b,
            A_log,
            dt_bias,
            ssm_states,
            cache_indices,
            cu_seqlens,
            chunk_indices,
            chunk_offsets,
            num_k_heads,
            num_v_heads,
            total_valid_tokens,
            ckpt_chunk_idx,
            ckpt_dst_slots,
            norm_weight,
            norm_eps,
            activation,
            z_source,
            z_offset,
        )
    return _triton_fn(
        mixed_qkv,
        a,
        b,
        A_log,
        dt_bias,
        ssm_states,
        cache_indices,
        cu_seqlens,
        chunk_indices,
        chunk_offsets,
        num_k_heads,
        num_v_heads,
        total_valid_tokens,
        ckpt_chunk_idx,
        ckpt_dst_slots,
    )


@register_impl(
    "attention.gdn.fused_gdn_prefill",
    "tilelang",
    supported_generations={Generation.ARCH35},
)
def _tilelang_impl(
    mixed_qkv,
    a,
    b,
    A_log,
    dt_bias,
    ssm_states,
    cache_indices,
    cu_seqlens,
    chunk_indices,
    chunk_offsets,
    num_k_heads,
    num_v_heads,
    total_valid_tokens,
    ckpt_chunk_idx,
    ckpt_dst_slots,
    norm_weight,
    norm_eps,
    activation,
    z_source,
    z_offset,
):
    return _run_tilelang_impl(
        mixed_qkv,
        a,
        b,
        A_log,
        dt_bias,
        ssm_states,
        cache_indices,
        cu_seqlens,
        chunk_indices,
        chunk_offsets,
        num_k_heads,
        num_v_heads,
        total_valid_tokens,
        ckpt_chunk_idx,
        ckpt_dst_slots,
        norm_weight,
        norm_eps,
        activation,
        z_source,
        z_offset,
    )


@register_impl(
    "attention.gdn.fused_gdn_prefill",
    "triton",
    supported_generations={Generation.ARCH35},
)
def _triton_impl(
    mixed_qkv,
    a,
    b,
    A_log,
    dt_bias,
    ssm_states,
    cache_indices,
    cu_seqlens,
    chunk_indices,
    chunk_offsets,
    num_k_heads,
    num_v_heads,
    total_valid_tokens,
    ckpt_chunk_idx,
    ckpt_dst_slots,
    norm_weight,
    norm_eps,
    activation,
    z_source,
    z_offset,
):
    return _run_triton_impl(
        mixed_qkv,
        a,
        b,
        A_log,
        dt_bias,
        ssm_states,
        cache_indices,
        cu_seqlens,
        chunk_indices,
        chunk_offsets,
        num_k_heads,
        num_v_heads,
        total_valid_tokens,
        ckpt_chunk_idx,
        ckpt_dst_slots,
        norm_weight,
        norm_eps,
        activation,
        z_source,
        z_offset,
    )


@register_impl(
    "attention.gdn.fused_gdn_prefill", "auto", supported_generations={Generation.ARCH35}
)
def _auto_impl(
    mixed_qkv,
    a,
    b,
    A_log,
    dt_bias,
    ssm_states,
    cache_indices,
    cu_seqlens,
    chunk_indices,
    chunk_offsets,
    num_k_heads,
    num_v_heads,
    total_valid_tokens,
    ckpt_chunk_idx,
    ckpt_dst_slots,
    norm_weight,
    norm_eps,
    activation,
    z_source,
    z_offset,
):
    use_tl = (
        os.environ.get("SGL_NPU_DISABLE_TILELANG", "0") != "1"
        and os.environ.get("SGL_NPU_DISABLE_FUSED_GDN_PREFILL_TILELANG", "0") != "1"
        and tilelang_available()
        and can_run_fused_gdn_prefill(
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
        )
    )
    if use_tl:
        return _run_tilelang_impl(
            mixed_qkv,
            a,
            b,
            A_log,
            dt_bias,
            ssm_states,
            cache_indices,
            cu_seqlens,
            chunk_indices,
            chunk_offsets,
            num_k_heads,
            num_v_heads,
            total_valid_tokens,
            ckpt_chunk_idx,
            ckpt_dst_slots,
            norm_weight,
            norm_eps,
            activation,
            z_source,
            z_offset,
        )
    if norm_weight is None:
        return _run_triton_impl(
            mixed_qkv,
            a,
            b,
            A_log,
            dt_bias,
            ssm_states,
            cache_indices,
            cu_seqlens,
            chunk_indices,
            chunk_offsets,
            num_k_heads,
            num_v_heads,
            total_valid_tokens,
            ckpt_chunk_idx,
            ckpt_dst_slots,
            norm_weight,
            norm_eps,
            activation,
            z_source,
            z_offset,
        )
    return _torch_native_impl(
        mixed_qkv,
        a,
        b,
        A_log,
        dt_bias,
        ssm_states,
        cache_indices,
        cu_seqlens,
        chunk_indices,
        chunk_offsets,
        num_k_heads,
        num_v_heads,
        total_valid_tokens,
        ckpt_chunk_idx,
        ckpt_dst_slots,
        norm_weight,
        norm_eps,
        activation,
        z_source,
        z_offset,
    )


@register_impl("attention.gdn.fused_gdn_prefill", "torch_native")
def _torch_native_impl(
    mixed_qkv,
    a,
    b,
    A_log,
    dt_bias,
    ssm_states,
    cache_indices,
    cu_seqlens,
    chunk_indices,
    chunk_offsets,
    num_k_heads,
    num_v_heads,
    total_valid_tokens,
    ckpt_chunk_idx,
    ckpt_dst_slots,
    norm_weight,
    norm_eps,
    activation,
    z_source,
    z_offset,
):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ....implementation.torch_native.attention.gdn.fused_gdn_prefill import (
            fused_gdn_prefill,
        )

        _torch_native_fn = fused_gdn_prefill
    return _torch_native_fn(
        mixed_qkv,
        a,
        b,
        A_log,
        dt_bias,
        ssm_states,
        cache_indices,
        cu_seqlens,
        chunk_indices,
        chunk_offsets,
        num_k_heads,
        num_v_heads,
        total_valid_tokens=total_valid_tokens,
        ckpt_chunk_idx=ckpt_chunk_idx,
        ckpt_dst_slots=ckpt_dst_slots,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        activation=activation,
        z_source=z_source,
        z_offset=z_offset,
    )


@register_operator("attention.gdn.fused_gdn_prefill")
def fused_gdn_prefill(
    mixed_qkv,
    a,
    b,
    A_log,
    dt_bias,
    ssm_states,
    cache_indices,
    cu_seqlens,
    chunk_indices,
    chunk_offsets,
    num_k_heads,
    num_v_heads,
    total_valid_tokens=None,
    ckpt_chunk_idx=None,
    ckpt_dst_slots=None,
    norm_weight=None,
    norm_eps=1e-6,
    activation="silu",
    z_source=None,
    z_offset=0,
    *,
    impl="auto",
):
    """Run Ascend 950 (arch35) fused GDN prefill with in-place state, checkpointing & optional Gated RMSNorm.

    ``auto`` selects TileLang-Ascend on ``Generation.ARCH35`` (zero intermediate W/U/ATTN/GCUM
    HBM traffic, BF16/FP32 SSM states, arbitrary varlen & non-pow2 NK, optional fused Gated
    RMSNorm overlapped with dH Cube GEMM), falling back to Triton or torch_native if disabled
    or unavailable.

    Args:
        mixed_qkv (torch.Tensor): Contiguous bfloat16 ``[T, >= (2*NK + NV)*128]``.
        a (torch.Tensor): Contiguous ``[T, NV]`` pre-softplus decay input.
        b (torch.Tensor): Contiguous ``[T, NV]`` pre-sigmoid beta input.
        A_log (torch.Tensor): ``[NV]`` log-A parameter.
        dt_bias (torch.Tensor): ``[NV]`` decay bias parameter.
        ssm_states (torch.Tensor): Contiguous writable ``[num_slots, NV, 128, 128]`` pool (BF16 or FP32).
        cache_indices (torch.Tensor): ``[B]`` int32 active slot indices per sequence (<0 skips).
        cu_seqlens (torch.Tensor): ``[B+1]`` int32 cumulative sequence lengths.
        chunk_indices (torch.Tensor | None): Optional ``[NT, 2]`` int32 ``(seq_id, chunk_id)`` table (used by Triton).
        chunk_offsets (torch.Tensor | None): Optional ``[B+1]`` int32 cumulative chunk counts (used by Triton).
        num_k_heads (int): Number of Q/K heads (divides ``num_v_heads``).
        num_v_heads (int): Number of V heads.
        total_valid_tokens (int | None): Valid token count; trailing padded rows are zeroed.
        ckpt_chunk_idx (torch.Tensor | None): Optional ``[B]`` int32 chunk index to snapshot.
        ckpt_dst_slots (torch.Tensor | None): Optional ``[B]`` int32 destination slots (<0 skips).
        norm_weight (torch.Tensor | None): Optional ``[128]`` RMSNorm weight to fuse Gated RMSNorm in-kernel.
        norm_eps (float): RMSNorm epsilon when ``norm_weight`` is provided.
        activation (str): Gate activation (``"silu"``, ``"swish"``, or ``"sigmoid"``).
        z_source (torch.Tensor | None): Optional ``[T, Z_COLS]`` bfloat16 tensor containing ``z``;
            defaults to ``mixed_qkv`` at offset ``(2*NK + NV)*128``.
        z_offset (int): Starting column offset of ``z`` in ``z_source``.
        impl (str): ``"auto"``, ``"tilelang"``, ``"triton"``, or ``"torch_native"``. Defaults to ``"auto"``.

    Returns:
        torch.Tensor: Contiguous bfloat16 ``[T, NV, 128]`` prefill output.
    """
    return get_impl_by_name("attention.gdn.fused_gdn_prefill", impl)(
        mixed_qkv,
        a,
        b,
        A_log,
        dt_bias,
        ssm_states,
        cache_indices,
        cu_seqlens,
        chunk_indices,
        chunk_offsets,
        num_k_heads,
        num_v_heads,
        total_valid_tokens,
        ckpt_chunk_idx,
        ckpt_dst_slots,
        norm_weight,
        norm_eps,
        activation,
        z_source,
        z_offset,
    )
