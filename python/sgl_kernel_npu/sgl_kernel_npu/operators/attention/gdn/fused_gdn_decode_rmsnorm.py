"""Public 5-in-1 fused GDN decode + gated RMSNorm with Ascend 950 CCE backend."""

from typing import Optional

import torch

from ...utils.generation import Generation
from ...utils.registry import get_impl_by_name, register_impl, register_operator

_torch_native_fn = None


def _cce_available() -> bool:
    return hasattr(torch.ops, "cce") and hasattr(
        torch.ops.cce, "fused_gdn_decode_rmsnorm"
    )


def can_run_fused_gdn_decode_rmsnorm(
    qkvz: torch.Tensor,
    ba: torch.Tensor,
    conv_weights_t: torch.Tensor,
    conv_states: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_weight: Optional[torch.Tensor],
    nk: int,
    nv: int,
    *,
    activation: str = "silu",
    conv_bias: Optional[torch.Tensor] = None,
) -> bool:
    """Check whether inputs satisfy the fused 5-in-1 GDN decode CCE contract."""
    if not _cce_available():
        return False
    if activation not in ("silu", "swish", "sigmoid"):
        return False
    if nk <= 0 or nv <= 0 or (nv % nk) != 0:
        return False
    qkv_dim = (2 * nk + nv) * 128
    qkvz_dim = qkv_dim + nv * 128
    if (
        not isinstance(qkvz, torch.Tensor)
        or qkvz.device.type != "npu"
        or qkvz.dtype != torch.bfloat16
        or qkvz.ndim != 2
        or qkvz.shape[1] != qkvz_dim
        or not qkvz.is_contiguous()
    ):
        return False
    batch = qkvz.shape[0]
    if (
        ba.device != qkvz.device
        or ba.dtype != torch.bfloat16
        or ba.shape != (batch, 2 * nv)
        or not ba.is_contiguous()
    ):
        return False
    if (
        conv_weights_t.device != qkvz.device
        or conv_weights_t.dtype != torch.bfloat16
        or conv_weights_t.shape != (4, qkv_dim)
        or not conv_weights_t.is_contiguous()
    ):
        return False
    if (
        conv_states.device != qkvz.device
        or conv_states.dtype != torch.bfloat16
        or conv_states.ndim != 3
        or conv_states.shape[1] < 3
        or conv_states.shape[2] != qkv_dim
        or not conv_states.is_contiguous()
    ):
        return False
    if (
        ssm_states.device != qkvz.device
        or ssm_states.dtype not in (torch.bfloat16, torch.float32)
        or ssm_states.ndim != 4
        or ssm_states.shape[1:] != (nv, 128, 128)
        or not ssm_states.is_contiguous()
    ):
        return False
    if (
        cache_indices.device != qkvz.device
        or cache_indices.dtype not in (torch.int32, torch.int64)
        or cache_indices.numel() != batch
    ):
        return False
    if (
        A_log.device != qkvz.device
        or A_log.dtype not in (torch.bfloat16, torch.float32)
        or A_log.numel() != nv
        or dt_bias.device != qkvz.device
        or dt_bias.dtype not in (torch.bfloat16, torch.float32)
        or dt_bias.numel() != nv
    ):
        return False
    if conv_bias is not None:
        if (
            conv_bias.device != qkvz.device
            or conv_bias.dtype not in (torch.bfloat16, torch.float32)
            or conv_bias.numel() != qkv_dim
        ):
            return False
    if norm_weight is not None:
        if (
            norm_weight.device != qkvz.device
            or norm_weight.dtype not in (torch.bfloat16, torch.float32)
            or norm_weight.numel() not in (128, nv * 128)
        ):
            return False
    return True


@register_impl(
    "attention.gdn.fused_gdn_decode_rmsnorm",
    "cce",
    supported_generations={Generation.ARCH35},
)
def _cce_impl(
    qkvz,
    ba,
    conv_weights_t,
    conv_states,
    ssm_states,
    cache_indices,
    A_log,
    dt_bias,
    norm_weight,
    nk,
    nv,
    *,
    scale=None,
    norm_eps=1e-6,
    activation="silu",
    conv_bias=None,
):
    if activation not in ("silu", "swish", "sigmoid"):
        raise ValueError(f"Unsupported activation: {activation}")
    if scale is None:
        scale = 128**-0.5
    return torch.ops.cce.fused_gdn_decode_rmsnorm(
        qkvz,
        ba,
        conv_weights_t,
        conv_states,
        ssm_states,
        cache_indices,
        A_log,
        dt_bias,
        norm_weight,
        nk,
        nv,
        float(scale),
        float(norm_eps),
        activation == "sigmoid",
        conv_bias,
    )


@register_impl(
    "attention.gdn.fused_gdn_decode_rmsnorm",
    "auto",
    supported_generations={Generation.ARCH35},
)
def _auto_arch35_impl(
    qkvz,
    ba,
    conv_weights_t,
    conv_states,
    ssm_states,
    cache_indices,
    A_log,
    dt_bias,
    norm_weight,
    nk,
    nv,
    *,
    scale=None,
    norm_eps=1e-6,
    activation="silu",
    conv_bias=None,
):
    if can_run_fused_gdn_decode_rmsnorm(
        qkvz,
        ba,
        conv_weights_t,
        conv_states,
        ssm_states,
        cache_indices,
        A_log,
        dt_bias,
        norm_weight,
        nk,
        nv,
        activation=activation,
        conv_bias=conv_bias,
    ):
        return _cce_impl(
            qkvz,
            ba,
            conv_weights_t,
            conv_states,
            ssm_states,
            cache_indices,
            A_log,
            dt_bias,
            norm_weight,
            nk,
            nv,
            scale=scale,
            norm_eps=norm_eps,
            activation=activation,
            conv_bias=conv_bias,
        )
    return _torch_native_impl(
        qkvz,
        ba,
        conv_weights_t,
        conv_states,
        ssm_states,
        cache_indices,
        A_log,
        dt_bias,
        norm_weight,
        nk,
        nv,
        scale=scale,
        norm_eps=norm_eps,
        activation=activation,
        conv_bias=conv_bias,
    )


@register_impl(
    "attention.gdn.fused_gdn_decode_rmsnorm",
    "auto",
    supported_generations={Generation.ARCH22},
)
@register_impl(
    "attention.gdn.fused_gdn_decode_rmsnorm",
    "torch_native",
    supported_generations={Generation.ARCH22, Generation.ARCH35},
)
def _torch_native_impl(
    qkvz,
    ba,
    conv_weights_t,
    conv_states,
    ssm_states,
    cache_indices,
    A_log,
    dt_bias,
    norm_weight,
    nk,
    nv,
    *,
    scale=None,
    norm_eps=1e-6,
    activation="silu",
    conv_bias=None,
):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ....implementation.torch_native.attention.gdn.fused_gdn_decode_rmsnorm import (
            fused_gdn_decode_rmsnorm as ref_fn,
        )

        _torch_native_fn = ref_fn
    return _torch_native_fn(
        qkvz,
        ba,
        conv_weights_t,
        conv_states,
        ssm_states,
        cache_indices,
        A_log,
        dt_bias,
        norm_weight,
        nk,
        nv,
        scale=scale,
        norm_eps=norm_eps,
        activation=activation,
        conv_bias=conv_bias,
    )


@register_operator("attention.gdn.fused_gdn_decode_rmsnorm")
def fused_gdn_decode_rmsnorm(
    qkvz: torch.Tensor,
    ba: torch.Tensor,
    conv_weights_t: torch.Tensor,
    conv_states: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_weight: Optional[torch.Tensor],
    nk: int,
    nv: int,
    *,
    scale: Optional[float] = None,
    norm_eps: float = 1e-6,
    activation: str = "silu",
    conv_bias: Optional[torch.Tensor] = None,
    impl: str = "auto",
) -> torch.Tensor:
    """5-in-1 fused GDN decode: conv1d(K=4)+SiLU -> Q/K L2Norm -> gating -> delta-rule -> Gated RMSNorm."""
    return get_impl_by_name("attention.gdn.fused_gdn_decode_rmsnorm", impl)(
        qkvz,
        ba,
        conv_weights_t,
        conv_states,
        ssm_states,
        cache_indices,
        A_log,
        dt_bias,
        norm_weight,
        nk,
        nv,
        scale=scale,
        norm_eps=norm_eps,
        activation=activation,
        conv_bias=conv_bias,
    )
