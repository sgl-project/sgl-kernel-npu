"""Source-faithful arch22 MegaMoE backed by vendored ops-transformer AscendC sources."""

from typing import Dict, List, Optional

import torch

_CLAMP_DEFAULT = 3.4028234663852886e38
_ALPHA_DEFAULT = 1.702
_BETA_DEFAULT = 1.0
_ALLOWED_ACTIVATION_KEYS = {
    "swiglu": frozenset(),
    "swiglustep": frozenset(),
    "swigluoai": frozenset({"alpha", "beta"}),
    "situglu": frozenset({"beta", "linear_beta"}),
}

_FLOAT8_E5M2_DTYPE_VALUE = 23
_FLOAT8_E4M3FN_DTYPE_VALUE = 24
_FLOAT4_E2M1_DTYPE_VALUE = 296


def _normalize_activation_params(
    activation: str,
    activation_clamp: Optional[float] = None,
    activation_params: Optional[Dict[str, float]] = None,
) -> List[float]:
    if activation not in _ALLOWED_ACTIVATION_KEYS:
        raise ValueError(
            f"Unsupported activation on arch22: {activation!r}; "
            f"expected one of {sorted(_ALLOWED_ACTIVATION_KEYS)}."
        )

    activation_params = activation_params or {}
    allowed = _ALLOWED_ACTIVATION_KEYS[activation]
    for key in activation_params:
        if key not in allowed:
            raise ValueError(
                f"Unknown activation param key {key!r} for activation {activation!r}; "
                f"allowed keys: {sorted(allowed)}."
            )

    if activation in ("swiglu", "swiglustep"):
        clamp = _CLAMP_DEFAULT if activation_clamp is None else float(activation_clamp)
        return [clamp]

    if activation == "swigluoai":
        clamp = _CLAMP_DEFAULT if activation_clamp is None else float(activation_clamp)
        alpha = float(activation_params.get("alpha", _ALPHA_DEFAULT))
        beta = float(activation_params.get("beta", _BETA_DEFAULT))
        return [clamp, alpha, beta]

    beta = float(activation_params.get("beta", _BETA_DEFAULT))
    values = [beta]
    if "linear_beta" in activation_params:
        values.append(float(activation_params["linear_beta"]))
    return values


def _is_fp8_or_fp4_type(value) -> bool:
    if value is None:
        return False
    if isinstance(value, int):
        return value in (
            _FLOAT8_E5M2_DTYPE_VALUE,
            _FLOAT8_E4M3FN_DTYPE_VALUE,
            _FLOAT4_E2M1_DTYPE_VALUE,
        )
    return value in (torch.float8_e5m2, torch.float8_e4m3fn)


def is_arch22_ascendc_available() -> bool:
    return hasattr(torch.ops.npu, "sgl_mega_moe")


def check_arch22_ascendc_supported(
    *,
    activation: str = "swiglu",
    scales: Optional[torch.Tensor] = None,
    weight1_type: Optional[int] = None,
    weight2_type: Optional[int] = None,
    shared_expert_quant_out_dtype: Optional[torch.dtype] = None,
    shared_weight1_type: Optional[int] = None,
    shared_weight2_type: Optional[int] = None,
    shared_l1_weights: Optional[List[torch.Tensor]] = None,
) -> Optional[str]:
    """Return None when supported, otherwise a human-readable fallback reason."""
    if not is_arch22_ascendc_available():
        return "torch.ops.npu.sgl_mega_moe is not built in this sgl-kernel-npu wheel"
    if activation not in _ALLOWED_ACTIVATION_KEYS:
        return f"activation {activation!r} is not supported on arch22"
    if scales is not None:
        return "scales is reserved and must be None on arch22"
    if any(
        _is_fp8_or_fp4_type(v)
        for v in (weight1_type, weight2_type, shared_weight1_type, shared_weight2_type)
    ):
        return "FP8/FP4 weight types are arch35-only"
    if shared_expert_quant_out_dtype is not None and shared_l1_weights:
        if _is_fp8_or_fp4_type(shared_expert_quant_out_dtype):
            return "shared FP8/FP4 quantization is arch35-only"
    return None


_GE_DTYPE_UNDEFINED = 28
_GE_DTYPE_BY_TORCH_DTYPE = {
    torch.int8: 2,
    torch.float16: 1,
    torch.bfloat16: 27,
}
_GE_DTYPE_BY_SCALAR_TYPE = {
    1: 2,
    5: 1,
    15: 27,
    28: _GE_DTYPE_UNDEFINED,
}


def _quant_out_dtype_to_ge(value) -> int:
    if value is None:
        return _GE_DTYPE_UNDEFINED
    if isinstance(value, torch.dtype):
        if value not in _GE_DTYPE_BY_TORCH_DTYPE:
            raise ValueError(f"Unsupported arch22 quant out dtype: {value!r}")
        return _GE_DTYPE_BY_TORCH_DTYPE[value]
    if isinstance(value, int) and not isinstance(value, bool):
        if value in _GE_DTYPE_BY_SCALAR_TYPE:
            return _GE_DTYPE_BY_SCALAR_TYPE[value]
        raise ValueError(f"Unsupported arch22 quant out dtype value: {value!r}")
    raise TypeError(
        f"arch22 quant out dtype must be torch.dtype, int or None, got {type(value).__name__}"
    )


def mega_moe_arch22(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    l1_weights: List[torch.Tensor],
    l2_weights: List[torch.Tensor],
    sym_buffer,
    *,
    l1_weights_sf: Optional[List[torch.Tensor]] = None,
    l2_weights_sf: Optional[List[torch.Tensor]] = None,
    l1_bias: Optional[List[torch.Tensor]] = None,
    l2_bias: Optional[List[torch.Tensor]] = None,
    x_active_mask: Optional[torch.Tensor] = None,
    scales: Optional[torch.Tensor] = None,
    activation: str = "swiglu",
    activation_clamp: Optional[float] = None,
    activation_params: Optional[Dict[str, float]] = None,
    weight1_type: Optional[int] = None,
    weight2_type: Optional[int] = None,
    shared_expert_quant_out_dtype: Optional[torch.dtype] = None,
    shared_weight1_type: Optional[int] = None,
    shared_weight2_type: Optional[int] = None,
    shared_l1_weights: Optional[List[torch.Tensor]] = None,
    shared_l2_weights: Optional[List[torch.Tensor]] = None,
    shared_l1_weights_sf: Optional[List[torch.Tensor]] = None,
    shared_l2_weights_sf: Optional[List[torch.Tensor]] = None,
    shared_l1_bias: Optional[List[torch.Tensor]] = None,
    shared_l2_bias: Optional[List[torch.Tensor]] = None,
):
    reason = check_arch22_ascendc_supported(
        activation=activation,
        scales=scales,
        weight1_type=weight1_type,
        weight2_type=weight2_type,
        shared_expert_quant_out_dtype=shared_expert_quant_out_dtype,
        shared_weight1_type=shared_weight1_type,
        shared_weight2_type=shared_weight2_type,
        shared_l1_weights=shared_l1_weights,
    )
    if reason is not None:
        raise RuntimeError(f"mega_moe impl='ascendc' is unavailable: {reason}")

    params_list = _normalize_activation_params(
        activation, activation_clamp, activation_params
    )
    clamp_value = -1.0 if activation_clamp is None else float(activation_clamp)
    return torch.ops.npu.sgl_mega_moe(
        sym_buffer.context,
        x,
        topk_ids,
        topk_weights,
        l1_weights,
        l2_weights,
        sym_buffer.num_experts,
        sym_buffer.ep_world_size,
        sym_buffer.ccl_buffer_size,
        weight_scales1=l1_weights_sf,
        weight_scales2=l2_weights_sf,
        bias1=l1_bias,
        bias2=l2_bias,
        x_active_mask=x_active_mask,
        shared_weight1=shared_l1_weights,
        shared_weight2=shared_l2_weights,
        shared_weight_scales1=shared_l1_weights_sf,
        shared_weight_scales2=shared_l2_weights_sf,
        shared_bias1=shared_l1_bias,
        shared_bias2=shared_l2_bias,
        mask_buffer=getattr(sym_buffer, "mask_buffer", None),
        max_recv_token_num=sym_buffer.max_recv_token_num,
        dispatch_quant_mode=sym_buffer.dispatch_quant_mode,
        combine_quant_mode=sym_buffer.combine_quant_mode,
        comm_alg=sym_buffer.comm_alg,
        num_max_tokens_per_rank=sym_buffer.num_max_tokens_per_rank,
        activation=activation,
        activation_clamp=clamp_value,
        activation_params=params_list,
        topo_type=getattr(sym_buffer, "topo_type", 0),
        rank_num_per_server=getattr(sym_buffer, "rank_num_per_server", 2),
        topk_weights_type=getattr(sym_buffer, "topk_weights_type", 0),
        combine_comm_mode=getattr(sym_buffer, "combine_comm_mode", 0),
        dispatch_quant_out_dtype=_quant_out_dtype_to_ge(
            getattr(sym_buffer, "dispatch_quant_out_dtype", None)
        ),
        shared_expert_quant_out_dtype=_quant_out_dtype_to_ge(
            shared_expert_quant_out_dtype
        ),
    )
