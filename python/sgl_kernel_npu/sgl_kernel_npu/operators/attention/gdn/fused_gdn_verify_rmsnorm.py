"""Public fused 3-in-1 GDN Speculative Verify + Gated RMSNorm operator."""

from __future__ import annotations

import os
from typing import Optional

import torch

from ...utils.generation import Generation
from ...utils.registry import get_impl_by_name, register_impl, register_operator
from ...utils.tilelang_utils import tilelang_available

_SUPPORTED_WEIGHT_DTYPES = (torch.bfloat16, torch.float32)
_SUPPORTED_ACTIVATIONS = ("silu", "swish", "sigmoid")

_tilelang_mod = None
_torch_native_fn = None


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


def create_gdn_verify_workspace():
    """Return a static verify/commit workspace (delegates to Triton workspace if present)."""
    try:
        from .fused_gdn_verify import create_gdn_verify_workspace as _triton_create_ws

        return _triton_create_ws()
    except ImportError:
        return FusedGDNVerifyWorkspace()


def _get_tilelang_mod():
    global _tilelang_mod
    if _tilelang_mod is None:
        from ....implementation.tilelang.attention.gdn import (
            fused_gdn_verify_rmsnorm as mod,
        )

        _tilelang_mod = mod
    return _tilelang_mod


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
    if head_dim != 128 or not (1 <= k_ver <= 16):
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
        and ssm_states.dtype in (torch.bfloat16, torch.float32)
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
    valid_cols = (in_cols == qkvz_dim) if apply_norm else (in_cols in (qkv_dim, qkvz_dim))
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


def _fallback_2kernel_impl(
    qkvz,
    ba,
    conv_weights_t,
    conv_states,
    A_log,
    dt_bias,
    ssm_states,
    cache_indices,
    norm_weight,
    batch_size,
    k_ver,
    num_k_heads,
    num_v_heads,
    head_dim,
    scale,
    eps,
    norm_eps,
    activation,
    query_start_loc,
    workspace,
    linear_layer_idx,
    conv_bias=None,
):
    if conv_bias is not None or k_ver == 1:
        return _torch_native_impl(
            qkvz,
            ba,
            conv_weights_t,
            conv_states,
            A_log,
            dt_bias,
            ssm_states,
            cache_indices,
            norm_weight,
            batch_size,
            k_ver,
            num_k_heads,
            num_v_heads,
            head_dim,
            scale,
            eps,
            norm_eps,
            activation,
            query_start_loc,
            workspace,
            linear_layer_idx,
            conv_bias,
        )
    try:
        from .fused_conv1d_gdn_verify import fused_conv1d_gdn_verify
        from .fused_rmsnorm_gated_strided_z import fused_rmsnorm_gated_strided_z
    except ImportError:
        return _torch_native_impl(
            qkvz,
            ba,
            conv_weights_t,
            conv_states,
            A_log,
            dt_bias,
            ssm_states,
            cache_indices,
            norm_weight,
            batch_size,
            k_ver,
            num_k_heads,
            num_v_heads,
            head_dim,
            scale,
            eps,
            norm_eps,
            activation,
            query_start_loc,
            workspace,
            linear_layer_idx,
            conv_bias,
        )

    dev = qkvz.device
    if batch_size == 0:
        return (
            torch.empty((0, num_v_heads * head_dim), dtype=qkvz.dtype, device=dev),
            torch.empty(
                (0, k_ver, num_k_heads, head_dim), dtype=torch.bfloat16, device=dev
            ),
            torch.empty(
                (0, k_ver, num_v_heads, head_dim), dtype=torch.bfloat16, device=dev
            ),
            torch.empty((0, k_ver, num_v_heads), dtype=torch.float32, device=dev),
        )

    core_out, rec_k, rec_v, rec_g = fused_conv1d_gdn_verify(
        qkvz,
        ba,
        conv_weights_t,
        conv_states,
        A_log,
        dt_bias,
        ssm_states,
        cache_indices,
        batch_size=batch_size,
        k_ver=k_ver,
        num_k_heads=num_k_heads,
        num_v_heads=num_v_heads,
        head_dim=head_dim,
        eps=eps,
        query_start_loc=query_start_loc,
        workspace=workspace,
        linear_layer_idx=linear_layer_idx,
    )
    if scale is not None:
        default_scale = float(head_dim**-0.5)
        if float(scale) != default_scale:
            core_out = (core_out.float() * (float(scale) / default_scale)).to(
                core_out.dtype
            )

    qkv_dim = (2 * num_k_heads + num_v_heads) * head_dim
    if norm_weight is None:
        out = core_out.reshape(batch_size * k_ver, num_v_heads * head_dim).to(qkvz.dtype)
    else:
        act = str(activation).lower()
        if act in ("silu", "swish"):
            out = fused_rmsnorm_gated_strided_z(
                core_out.view(batch_size * k_ver, num_v_heads, head_dim).contiguous(),
                qkvz[: batch_size * k_ver],
                norm_weight,
                qkv_dim,
                norm_eps,
            )
        elif act == "sigmoid":
            x = core_out.view(batch_size * k_ver, num_v_heads, head_dim).float()
            z = (
                qkvz[: batch_size * k_ver, qkv_dim : qkv_dim + num_v_heads * head_dim]
                .view(batch_size * k_ver, num_v_heads, head_dim)
                .float()
            )
            rstd = torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + float(norm_eps))
            out = (
                ((x * rstd) * norm_weight.float()[None, None, :] * torch.sigmoid(z))
                .reshape(batch_size * k_ver, num_v_heads * head_dim)
                .to(qkvz.dtype)
            )
        else:
            raise ValueError(f"Unsupported activation: {activation!r}")

    # Deterministically zero invalid/padded slots without host sync (NPUGraph-safe).
    has_qsl = (
        query_start_loc is not None
        and query_start_loc.ndim == 1
        and query_start_loc.shape[0] >= batch_size + 1
    )
    valid = cache_indices[:batch_size] >= 0
    if has_qsl:
        valid = valid & (
            query_start_loc[1 : batch_size + 1] > query_start_loc[:batch_size]
        )
    out = out.view(batch_size, k_ver, num_v_heads * head_dim)
    out = torch.where(valid[:, None, None], out, torch.zeros_like(out)).reshape(
        batch_size * k_ver, num_v_heads * head_dim
    )
    return out, rec_k, rec_v, rec_g


@register_impl(
    "attention.gdn.fused_gdn_verify_rmsnorm",
    "auto",
    supported_generations={Generation.ARCH35},
)
def _auto_arch35_impl(
    qkvz,
    ba,
    conv_weights_t,
    conv_states,
    A_log,
    dt_bias,
    ssm_states,
    cache_indices,
    norm_weight,
    batch_size,
    k_ver,
    num_k_heads,
    num_v_heads,
    head_dim,
    scale,
    eps,
    norm_eps,
    activation,
    query_start_loc,
    workspace,
    linear_layer_idx,
    conv_bias,
):
    if (
        os.environ.get("SGL_NPU_DISABLE_FUSED_GDN_VERIFY_TILELANG", "0") != "1"
        and tilelang_available()
        and can_run_fused_gdn_verify_rmsnorm(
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
        )
    ):
        return _get_tilelang_mod().fused_gdn_verify_rmsnorm(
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
            scale=scale,
            eps=eps,
            norm_eps=norm_eps,
            activation=activation,
            query_start_loc=query_start_loc,
            workspace=workspace,
            linear_layer_idx=linear_layer_idx,
            conv_bias=conv_bias,
        )
    return _fallback_2kernel_impl(
        qkvz,
        ba,
        conv_weights_t,
        conv_states,
        A_log,
        dt_bias,
        ssm_states,
        cache_indices,
        norm_weight,
        batch_size,
        k_ver,
        num_k_heads,
        num_v_heads,
        head_dim,
        scale,
        eps,
        norm_eps,
        activation,
        query_start_loc,
        workspace,
        linear_layer_idx,
        conv_bias,
    )


@register_impl(
    "attention.gdn.fused_gdn_verify_rmsnorm",
    "tilelang",
    supported_generations={Generation.ARCH35},
)
def _tilelang_impl(
    qkvz,
    ba,
    conv_weights_t,
    conv_states,
    A_log,
    dt_bias,
    ssm_states,
    cache_indices,
    norm_weight,
    batch_size,
    k_ver,
    num_k_heads,
    num_v_heads,
    head_dim,
    scale,
    eps,
    norm_eps,
    activation,
    query_start_loc,
    workspace,
    linear_layer_idx,
    conv_bias,
):
    return _get_tilelang_mod().fused_gdn_verify_rmsnorm(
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
        scale=scale,
        eps=eps,
        norm_eps=norm_eps,
        activation=activation,
        query_start_loc=query_start_loc,
        workspace=workspace,
        linear_layer_idx=linear_layer_idx,
        conv_bias=conv_bias,
    )


@register_impl(
    "attention.gdn.fused_gdn_verify_rmsnorm",
    "triton",
    supported_generations={Generation.ARCH35},
)
def _triton_fallback_impl(
    qkvz,
    ba,
    conv_weights_t,
    conv_states,
    A_log,
    dt_bias,
    ssm_states,
    cache_indices,
    norm_weight,
    batch_size,
    k_ver,
    num_k_heads,
    num_v_heads,
    head_dim,
    scale,
    eps,
    norm_eps,
    activation,
    query_start_loc,
    workspace,
    linear_layer_idx,
    conv_bias,
):
    return _fallback_2kernel_impl(
        qkvz,
        ba,
        conv_weights_t,
        conv_states,
        A_log,
        dt_bias,
        ssm_states,
        cache_indices,
        norm_weight,
        batch_size,
        k_ver,
        num_k_heads,
        num_v_heads,
        head_dim,
        scale,
        eps,
        norm_eps,
        activation,
        query_start_loc,
        workspace,
        linear_layer_idx,
        conv_bias,
    )


@register_impl("attention.gdn.fused_gdn_verify_rmsnorm", "torch_native")
def _torch_native_impl(
    qkvz,
    ba,
    conv_weights_t,
    conv_states,
    A_log,
    dt_bias,
    ssm_states,
    cache_indices,
    norm_weight,
    batch_size,
    k_ver,
    num_k_heads,
    num_v_heads,
    head_dim,
    scale,
    eps,
    norm_eps,
    activation,
    query_start_loc,
    workspace,
    linear_layer_idx,
    conv_bias,
):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ....implementation.torch_native.attention.gdn.fused_gdn_verify_rmsnorm import (
            fused_gdn_verify_rmsnorm,
        )

        _torch_native_fn = fused_gdn_verify_rmsnorm
    return _torch_native_fn(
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
        scale=scale,
        eps=eps,
        norm_eps=norm_eps,
        activation=activation,
        query_start_loc=query_start_loc,
        workspace=workspace,
        linear_layer_idx=linear_layer_idx,
        conv_bias=conv_bias,
    )


@register_operator("attention.gdn.fused_gdn_verify_rmsnorm")
def fused_gdn_verify_rmsnorm(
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
    impl: str = "auto",
):
    """Fused 3-in-1 GDN Speculative Verify (Conv1d + WY + Cube Verify + optional Gated RMSNorm).

    Updates ``conv_states`` in place, writes compact verify records ``(rec_k, rec_v, rec_g)``
    into ``workspace`` (or fresh tensors when ``workspace is None``), and returns
    ``(out, rec_k, rec_v, rec_g)`` where ``out`` is contiguous BF16 ``[B * K_VER, NV * 128]``.
    ``auto`` selects TileLang on ``Generation.ARCH35`` across ``k_ver in [1, 16]``,
    ``G in [1, 8]``, BF16/FP32 ``ssm_states``, optional ``conv_bias``, and optional
    ``norm_weight=None``.
    """
    return get_impl_by_name("attention.gdn.fused_gdn_verify_rmsnorm", impl)(
        qkvz,
        ba,
        conv_weights_t,
        conv_states,
        A_log,
        dt_bias,
        ssm_states,
        cache_indices,
        norm_weight,
        batch_size,
        k_ver,
        num_k_heads,
        num_v_heads,
        head_dim,
        scale,
        eps,
        norm_eps,
        activation,
        query_start_loc,
        workspace,
        linear_layer_idx,
        conv_bias,
    )
