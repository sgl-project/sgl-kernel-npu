"""Shared constants, metadata guards, and workspace helpers for TileLang GDN kernels.

Intentionally keeps zero ``tilelang`` imports so ``operators/attention/gdn`` can
re-export metadata guards and workspace helpers with zero import-time side effects.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch

_D = 128
_SUPPORTED_WEIGHT_DTYPES = (torch.bfloat16, torch.float32)
_SUPPORTED_ACTIVATIONS = ("silu", "swish", "sigmoid")

DTYPE_TO_TL = {
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
}


def normalize_activation(activation: str) -> str:
    act = str(activation).lower()
    if act in ("silu", "swish"):
        return "silu"
    if act == "sigmoid":
        return "sigmoid"
    raise ValueError(f"Unsupported GDN output gate activation: {activation!r}")


def narrow_bounded_int32(tensor: torch.Tensor, upper: int) -> torch.Tensor:
    """Narrow an integer index tensor to contiguous int32 without wrap-around aliasing.

    For non-int32 inputs (e.g. ``torch.int64``), values outside ``[0, upper)``
    are mapped to ``-1`` on-device (zero host-device synchronization,
    ACLGraph-safe) before casting to ``torch.int32``, preventing out-of-range
    values such as ``2**32 + slot`` or ``-2**32`` from wrapping modulo ``2**32``
    into valid slots or steps.
    """
    if tensor.dtype == torch.int32:
        return tensor.contiguous()
    invalid = (tensor < 0) | (tensor >= upper)
    return tensor.masked_fill(invalid, -1).to(torch.int32).contiguous()


class FusedGDNVerifyWorkspace:
    """Lightweight ACLGraph-safe static workspace holding compact verify commit records."""

    def __init__(self) -> None:
        self.rec_k_all: Optional[torch.Tensor] = None
        self.rec_v_all: Optional[torch.Tensor] = None
        self.rec_g_all: Optional[torch.Tensor] = None
        self.max_bs: int = 0
        self.k_ver: int = 0
        self.num_layers: int = 0
        self.nk: int = 0
        self.nv: int = 0
        self.head_dim: int = 0

    def ensure_allocated(
        self,
        *,
        num_layers: int,
        min_bs: int,
        k_ver: int,
        nk: int,
        nv: int,
        head_dim: int,
        device: torch.device,
    ) -> bool:
        if (
            self.rec_k_all is not None
            and self.rec_k_all.device == device
            and self.num_layers == num_layers
            and self.max_bs >= min_bs
            and self.k_ver == k_ver
            and self.nk == nk
            and self.nv == nv
            and self.head_dim == head_dim
        ):
            return True
        if torch.get_device_module().is_current_stream_capturing():
            return False
        alloc_bs = max(min_bs, self.max_bs, 64)
        self.rec_k_all = torch.empty(
            (num_layers, alloc_bs, k_ver, nk, head_dim),
            dtype=torch.bfloat16,
            device=device,
        )
        self.rec_v_all = torch.empty(
            (num_layers, alloc_bs, k_ver, nv, head_dim),
            dtype=torch.bfloat16,
            device=device,
        )
        self.rec_g_all = torch.empty(
            (num_layers, alloc_bs, k_ver, nv),
            dtype=torch.float32,
            device=device,
        )
        self.max_bs = alloc_bs
        self.k_ver = k_ver
        self.num_layers = num_layers
        self.nk = nk
        self.nv = nv
        self.head_dim = head_dim
        return True


def create_gdn_verify_workspace() -> FusedGDNVerifyWorkspace:
    """Return an ACLGraph-safe static verify/commit workspace."""
    return FusedGDNVerifyWorkspace()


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


def can_run_fused_gdn_commit(
    ssm_states_all: torch.Tensor,
    rec_k_all: torch.Tensor,
    rec_v_all: torch.Tensor,
    rec_g_all: torch.Tensor,
    dst_slots: torch.Tensor,
    last_steps: torch.Tensor,
    track_slots: Optional[torch.Tensor] = None,
    track_steps: Optional[torch.Tensor] = None,
) -> bool:
    """Fast metadata-only check (zero device sync, zero TileLang import) for TileLang all-layer Commit."""
    if (
        ssm_states_all.device.type != "npu"
        or ssm_states_all.ndim != 5
        or rec_k_all.ndim != 5
        or rec_v_all.ndim != 5
        or rec_g_all.ndim != 4
        or dst_slots.ndim != 1
        or last_steps.ndim != 1
    ):
        return False

    dev = ssm_states_all.device
    if not (
        rec_k_all.device == dev
        and rec_v_all.device == dev
        and rec_g_all.device == dev
        and dst_slots.device == dev
        and last_steps.device == dev
    ):
        return False

    if not (
        ssm_states_all.dtype in _SUPPORTED_WEIGHT_DTYPES
        and rec_k_all.dtype == torch.bfloat16
        and rec_v_all.dtype == torch.bfloat16
        and rec_g_all.dtype == torch.float32
        and dst_slots.dtype in (torch.int32, torch.int64)
        and last_steps.dtype in (torch.int32, torch.int64)
    ):
        return False

    if not (
        ssm_states_all.is_contiguous()
        and rec_k_all.is_contiguous()
        and rec_v_all.is_contiguous()
        and rec_g_all.is_contiguous()
        and dst_slots.is_contiguous()
        and last_steps.is_contiguous()
    ):
        return False

    num_layers, _, nv, d1, d2 = ssm_states_all.shape
    k_ver = rec_k_all.shape[2]
    nk = rec_k_all.shape[3]
    bs = dst_slots.shape[0]
    if (
        d1 != _D
        or d2 != _D
        or not (1 <= k_ver <= 16)
        or nk <= 0
        or nv <= 0
        or nv % nk != 0
        or dst_slots.shape != last_steps.shape
        or rec_k_all.shape[0] != num_layers
        or rec_v_all.shape[0] != num_layers
        or rec_g_all.shape[0] != num_layers
        or rec_k_all.shape[1] < bs
        or rec_v_all.shape[1] < bs
        or rec_g_all.shape[1] < bs
        or rec_v_all.shape[2] != k_ver
        or rec_v_all.shape[3] != nv
        or rec_v_all.shape[4] != _D
        or rec_k_all.shape[4] != _D
        or rec_g_all.shape[2] != k_ver
        or rec_g_all.shape[3] != nv
    ):
        return False

    if track_slots is not None and track_steps is not None:
        return (
            track_slots.device == dev
            and track_steps.device == dev
            and track_slots.dtype in (torch.int32, torch.int64)
            and track_steps.dtype in (torch.int32, torch.int64)
            and track_slots.shape == (bs,)
            and track_steps.shape == (bs,)
            and track_slots.is_contiguous()
            and track_steps.is_contiguous()
        )
    return True


def can_run_fused_gdn_decode_rmsnorm(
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
    activation: str = "silu",
    conv_bias: Optional[torch.Tensor] = None,
) -> bool:
    """Fast metadata-only check (zero device sync, zero TileLang import) for TileLang 3-in-1 GDN Decode."""
    apply_norm = norm_weight is not None
    if apply_norm and str(activation).lower() not in _SUPPORTED_ACTIVATIONS:
        return False
    if (
        projected_states_qkvz.device.type != "npu"
        or projected_states_qkvz.ndim != 2
        or projected_states_ba.ndim != 2
        or conv_weights_t.ndim != 2
        or conv_state.ndim != 3
        or ssm_state.ndim != 4
        or cache_indices.ndim != 1
        or A_log.ndim != 1
        or dt_bias.ndim != 1
        or (apply_norm and norm_weight.ndim != 1)
        or (conv_bias is not None and conv_bias.ndim != 1)
    ):
        return False

    dev = projected_states_qkvz.device
    if not (
        projected_states_ba.device == dev
        and conv_weights_t.device == dev
        and conv_state.device == dev
        and ssm_state.device == dev
        and cache_indices.device == dev
        and A_log.device == dev
        and dt_bias.device == dev
        and (not apply_norm or norm_weight.device == dev)
        and (conv_bias is None or conv_bias.device == dev)
    ):
        return False

    if not (
        projected_states_qkvz.dtype == torch.bfloat16
        and projected_states_ba.dtype == torch.bfloat16
        and conv_weights_t.dtype == torch.bfloat16
        and conv_state.dtype == torch.bfloat16
        and ssm_state.dtype in _SUPPORTED_WEIGHT_DTYPES
        and cache_indices.dtype in (torch.int32, torch.int64)
        and A_log.dtype in _SUPPORTED_WEIGHT_DTYPES
        and dt_bias.dtype in _SUPPORTED_WEIGHT_DTYPES
        and (not apply_norm or norm_weight.dtype in _SUPPORTED_WEIGHT_DTYPES)
        and (conv_bias is None or conv_bias.dtype in _SUPPORTED_WEIGHT_DTYPES)
    ):
        return False

    if not (
        projected_states_qkvz.is_contiguous()
        and projected_states_ba.is_contiguous()
        and conv_weights_t.is_contiguous()
        and conv_state.is_contiguous()
        and ssm_state.is_contiguous()
        and cache_indices.is_contiguous()
        and A_log.is_contiguous()
        and dt_bias.is_contiguous()
        and (not apply_norm or norm_weight.is_contiguous())
        and (conv_bias is None or conv_bias.is_contiguous())
    ):
        return False

    nk = int(num_k_heads)
    nv = int(num_v_heads)
    if nk <= 0 or nv <= 0 or nv % nk != 0 or not (1 <= nv // nk <= 8):
        return False

    d = int(ssm_state.shape[2])
    if d != _D or int(ssm_state.shape[3]) != d or int(ssm_state.shape[1]) != nv:
        return False

    bs = int(projected_states_qkvz.shape[0])
    qkv_dim = (2 * nk + nv) * d
    qkvz_dim = qkv_dim + nv * d
    in_cols = int(projected_states_qkvz.shape[1])
    valid_cols = (
        (in_cols == qkvz_dim) if apply_norm else (in_cols in (qkv_dim, qkvz_dim))
    )
    return (
        valid_cols
        and int(projected_states_ba.shape[0]) == bs
        and int(projected_states_ba.shape[1]) == 2 * nv
        and int(cache_indices.shape[0]) == bs
        and int(conv_weights_t.shape[0]) == 4
        and int(conv_weights_t.shape[1]) == qkv_dim
        and int(conv_state.shape[1]) >= 3
        and int(conv_state.shape[2]) == qkv_dim
        and int(conv_state.shape[0]) == int(ssm_state.shape[0])
        and int(A_log.shape[0]) == nv
        and int(dt_bias.shape[0]) == nv
        and (not apply_norm or int(norm_weight.shape[0]) == d)
        and (conv_bias is None or int(conv_bias.shape[0]) == qkv_dim)
    )


def can_run_fused_gdn_verify_rmsnorm(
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
    query_start_loc: Optional[torch.Tensor] = None,
    activation: str = "silu",
    conv_bias: Optional[torch.Tensor] = None,
) -> bool:
    """Fast metadata-only check (zero device sync, zero TileLang import) for TileLang 3-in-1 Verify+RMSNorm."""
    apply_norm = norm_weight is not None
    if apply_norm and str(activation).lower() not in _SUPPORTED_ACTIVATIONS:
        return False
    if head_dim != _D or not (1 <= k_ver <= 16):
        return False
    # FP32 SSM states double UB footprint in the general verify pipeline; cap k_ver <= 8
    # so Z3 loop scheduling stays within per-AIV UB capacity (121856 B).
    if ssm_states.dtype == torch.float32 and k_ver > 8:
        return False
    if num_k_heads <= 0 or num_v_heads <= 0 or num_v_heads % num_k_heads != 0:
        return False
    g_ratio = num_v_heads // num_k_heads
    if not (1 <= g_ratio <= 8):
        return False

    if (
        qkvz.device.type != "npu"
        or qkvz.ndim != 2
        or ba.ndim != 2
        or conv_weights_t.ndim != 2
        or conv_states.ndim != 3
        or ssm_states.ndim != 4
        or cache_indices.ndim != 1
        or A_log.ndim != 1
        or dt_bias.ndim != 1
        or (apply_norm and norm_weight.ndim != 1)
        or (conv_bias is not None and conv_bias.ndim != 1)
    ):
        return False

    dev = qkvz.device
    if not (
        ba.device == dev
        and conv_weights_t.device == dev
        and conv_states.device == dev
        and ssm_states.device == dev
        and cache_indices.device == dev
        and A_log.device == dev
        and dt_bias.device == dev
        and (not apply_norm or norm_weight.device == dev)
        and (conv_bias is None or conv_bias.device == dev)
    ):
        return False
    if query_start_loc is not None and (
        query_start_loc.device != dev
        or query_start_loc.ndim != 1
        or query_start_loc.dtype not in (torch.int32, torch.int64)
        or not query_start_loc.is_contiguous()
    ):
        return False

    if not (
        qkvz.dtype == torch.bfloat16
        and ba.dtype == torch.bfloat16
        and conv_weights_t.dtype == torch.bfloat16
        and conv_states.dtype == torch.bfloat16
        and ssm_states.dtype in _SUPPORTED_WEIGHT_DTYPES
        and cache_indices.dtype in (torch.int32, torch.int64)
        and A_log.dtype in _SUPPORTED_WEIGHT_DTYPES
        and dt_bias.dtype in _SUPPORTED_WEIGHT_DTYPES
        and (not apply_norm or norm_weight.dtype in _SUPPORTED_WEIGHT_DTYPES)
        and (conv_bias is None or conv_bias.dtype in _SUPPORTED_WEIGHT_DTYPES)
    ):
        return False

    if not (
        qkvz.is_contiguous()
        and ba.is_contiguous()
        and conv_weights_t.is_contiguous()
        and conv_states.is_contiguous()
        and ssm_states.is_contiguous()
        and cache_indices.is_contiguous()
        and A_log.is_contiguous()
        and dt_bias.is_contiguous()
        and (not apply_norm or norm_weight.is_contiguous())
        and (conv_bias is None or conv_bias.is_contiguous())
    ):
        return False

    qkv_dim = (2 * num_k_heads + num_v_heads) * head_dim
    qkvz_dim = qkv_dim + num_v_heads * head_dim
    in_cols = int(qkvz.shape[1])
    valid_cols = (
        (in_cols == qkvz_dim) if apply_norm else (in_cols in (qkv_dim, qkvz_dim))
    )
    return (
        qkvz.shape[0] >= batch_size * k_ver
        and valid_cols
        and ba.shape[0] >= batch_size * k_ver
        and ba.shape[1] == 2 * num_v_heads
        and conv_weights_t.shape == (4, qkv_dim)
        and conv_states.shape[1:] == (k_ver + 2, qkv_dim)
        and ssm_states.shape[1:] == (num_v_heads, head_dim, head_dim)
        and ssm_states.shape[0] >= 1
        and cache_indices.shape[0] >= batch_size
        and A_log.shape[0] == num_v_heads
        and dt_bias.shape[0] == num_v_heads
        and (not apply_norm or norm_weight.shape[0] == head_dim)
        and (conv_bias is None or conv_bias.shape[0] == qkv_dim)
    )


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
    ckpt_chunk_idx: Optional[torch.Tensor] = None,
    ckpt_dst_slots: Optional[torch.Tensor] = None,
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
    t_tot = int(mixed_qkv.shape[0])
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
        a.dtype in _SUPPORTED_WEIGHT_DTYPES
        and b.dtype in _SUPPORTED_WEIGHT_DTYPES
        and A_log.dtype in _SUPPORTED_WEIGHT_DTYPES
        and dt_bias.dtype in _SUPPORTED_WEIGHT_DTYPES
        and ssm_states.dtype in _SUPPORTED_WEIGHT_DTYPES
        and cache_indices.dtype == torch.int32
        and cu_seqlens.dtype == torch.int32
    ):
        return False
    if (
        a.ndim != 2
        or a.shape != (t_tot, nv)
        or b.ndim != 2
        or b.shape != (t_tot, nv)
        or A_log.ndim != 1
        or A_log.shape != (nv,)
        or dt_bias.ndim != 1
        or dt_bias.shape != (nv,)
        or cu_seqlens.ndim != 1
        or cu_seqlens.shape[0] < 1
        or cache_indices.ndim != 1
        or cache_indices.shape[0] != cu_seqlens.shape[0] - 1
        or ssm_states.ndim != 4
        or ssm_states.shape[1:] != (nv, _D, _D)
    ):
        return False
    num_seqs = int(cache_indices.shape[0])
    if (ckpt_chunk_idx is None) != (ckpt_dst_slots is None):
        return False
    if ckpt_chunk_idx is not None and ckpt_dst_slots is not None:
        if (
            ckpt_chunk_idx.device != dev
            or ckpt_dst_slots.device != dev
            or ckpt_chunk_idx.ndim != 1
            or ckpt_dst_slots.ndim != 1
            or ckpt_chunk_idx.shape[0] != num_seqs
            or ckpt_dst_slots.shape[0] != num_seqs
            or ckpt_chunk_idx.dtype != torch.int32
            or ckpt_dst_slots.dtype != torch.int32
            or not ckpt_chunk_idx.is_contiguous()
            or not ckpt_dst_slots.is_contiguous()
        ):
            return False
    if norm_weight is not None:
        if (
            norm_weight.device != dev
            or norm_weight.ndim != 1
            or norm_weight.shape[0] != _D
            or norm_weight.dtype not in _SUPPORTED_WEIGHT_DTYPES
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
            or z_src.shape[0] < t_tot
            or z_off < 0
            or z_off + nv * _D > z_src.shape[-1]
        ):
            return False
    return True
