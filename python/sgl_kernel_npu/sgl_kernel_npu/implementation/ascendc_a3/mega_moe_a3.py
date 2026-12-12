"""Native A3 MegaMoE (``torch.ops.npu.mega_moe_a3``) Python wrapper.

The wrapper keeps the provider's ``mega_moe`` calling convention, so sglang's
adapter does not change. It

* checks each call against what the kernel supports and raises
  :class:`MegaMoeA3NotSupported` otherwise (the operator then falls back to the
  ``cann_ops_transformer`` provider),
* converts the provider's per-channel scales (uint64 with fp32 bits in the low
  word) to compact fp32 tensors once per weight tensor,
* owns the per-communicator epoch counter that the kernel uses to tag its
  cross-rank flags.

Environment:

``SGL_MEGA_MOE_A3_NATIVE``   ``provider`` (default): ``impl="auto"`` is the provider.
                             ``auto``: ``impl="auto"`` is this kernel on arch22, with
                             fallback to the provider for unsupported calls.
``SGL_MEGA_MOE_A3_TIMING``   ``1``: record kernel phase cycles; read them with
                             :func:`last_phase_cycles`.
"""

from __future__ import annotations

import os
from typing import Any, Optional

import torch

_NATIVE_OP = "mega_moe_a3"
_EPOCH_ATTR = "_sgl_mega_moe_a3_epoch"

HEAD_RESERVED = 16 * 1024 * 1024
TAIL_RESERVED = 1024 * 1024
FLAG_STRIDE = 512
MAX_CAPACITY = 1024
MAX_HIDDEN = 4096
MAX_COUNTS_BYTES = 64 * 1024
PHASE_SLOTS = 16
TIME_STRIDE = 128

# Activation codes of the kernel; must match mega_moe_a3_layout.h / the op tiling.
ACT_SWIGLU = 0
ACT_SWIGLU_CLAMP = 1
ACT_SWIGLU_STEP = 2
ACT_SWIGLU_OAI = 3
ACT_SITU = 4

_scale_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
_last_phase_cycles: Optional[torch.Tensor] = None
# (configuration key) -> all ranks of the communicator run the native kernel.
_decision_cache: dict[tuple, bool] = {}


class MegaMoeA3NotSupported(RuntimeError):
    """The call cannot run on the native kernel; the caller should use the provider."""


def native_mode() -> str:
    """``"provider"`` or ``"auto"``; read once at operator import time."""

    value = os.environ.get("SGL_MEGA_MOE_A3_NATIVE", "provider").strip().lower()
    return "auto" if value in ("auto", "1", "true", "on") else "provider"


def timing_enabled() -> bool:
    return os.environ.get("SGL_MEGA_MOE_A3_TIMING", "0").strip().lower() in (
        "1",
        "true",
        "on",
    )


def probe_stage() -> int:
    """Which stage the kernel stops after: 0 is a full run.

    The kernel returns from ``stage`` instead of continuing, which turns an
    unknown hang into a set of runs whose last completed stage is visible in
    ``last_phase_cycles``. Diagnostics only; the value reaches the kernel as the
    ``timing`` attribute, where 10 + stage selects the stop.
    """

    try:
        return max(0, int(os.environ.get("SGL_MEGA_MOE_A3_STAGE", "0")))
    except ValueError:
        return 0


def last_phase_cycles() -> Optional[torch.Tensor]:
    """Phase cycle stamps of the last call as ``int64[16, 128]`` on the host, or None.

    Row ``slot`` holds one stamp per core: ``slot * 128 + core``. Vector cores use
    their global AIV index (0..2N-1), cube cores their block index. Slots:
    0 entry, 1 counts exchanged, 2 rows arrived, 3 GMM1 done, 4 activation
    quantized, 5 GMM2 done, 6 outputs pushed, 7 incoming outputs arrived,
    8 combine done (vector cores); 9..14 = entry, counts, rows, GMM1,
    activation quantized, GMM2 (cube cores). Stamps are ``GetSystemCycle()``
    values of the core that wrote them.
    """

    return _last_phase_cycles


def clear_scale_cache() -> None:
    """Drops the compact-scale cache (tests that rebuild weights call this)."""

    _scale_cache.clear()


def window_bytes(
    cap: int, ep_size: int, topk: int, hidden: int, num_experts: int
) -> int:
    """Bytes of the symmetric window the kernel needs; mirrors ComputeWindowLayout."""

    def align(value: int) -> int:
        return (value + 511) // 512 * 512

    max_rows = cap * ep_size * topk
    off_scale = align(HEAD_RESERVED + max_rows * hidden)
    off_meta = align(off_scale + max_rows * 4)
    off_d = align(off_meta + max_rows * 4)
    off_counts = align(off_d + cap * topk * hidden * 2)
    off_flags = align(off_counts + ep_size * num_experts * 4)
    return off_flags + 3 * FLAG_STRIDE + TAIL_RESERVED


def _activation_args(
    activation: str, clamp: Optional[float], params: Optional[dict]
) -> tuple[int, float, float, float]:
    clamp = float(clamp) if clamp is not None else 0.0
    params = params or {}
    if activation == "swiglu":
        return (
            (ACT_SWIGLU_CLAMP, clamp, 0.0, 0.0)
            if clamp > 0
            else (ACT_SWIGLU, 0.0, 0.0, 0.0)
        )
    if activation == "swiglustep":
        if clamp <= 0:
            return ACT_SWIGLU, 0.0, 0.0, 0.0
        return ACT_SWIGLU_STEP, clamp, 0.0, 0.0
    if activation == "swigluoai":
        return (
            ACT_SWIGLU_OAI,
            clamp,
            float(params.get("alpha", 1.702)),
            float(params.get("beta", 1.0)),
        )
    if activation == "situglu":
        beta = float(params.get("beta", 1.0))
        linear_beta = float(params.get("linear_beta", 0.0))
        if beta <= 0 or linear_beta < 0:
            raise MegaMoeA3NotSupported(
                f"invalid situglu parameters beta={beta}, linear_beta={linear_beta}"
            )
        return ACT_SITU, 0.0, beta, linear_beta
    raise MegaMoeA3NotSupported(f"activation {activation!r} is not implemented")


def _compact_scale(scale: torch.Tensor, channels: int) -> torch.Tensor:
    """fp32 view of a per-channel scale tensor; uint64 inputs keep their low word."""

    if scale.dtype == torch.float32:
        if scale.numel() != channels:
            raise MegaMoeA3NotSupported(
                "per-channel scale length does not match the weight"
            )
        return scale.contiguous()
    if scale.dtype not in (torch.int64, torch.uint64):
        raise MegaMoeA3NotSupported(f"unsupported scale dtype {scale.dtype}")
    if scale.numel() != channels:
        raise MegaMoeA3NotSupported(
            "per-channel scale length does not match the weight"
        )
    cached = _scale_cache.get(scale.data_ptr())
    if cached is not None and cached[0] is scale:
        return cached[1]
    # The CANN provider stores fp32 bits in the low word of each uint64.
    compact = scale.view(torch.int32)[::2].contiguous().view(torch.float32)
    _scale_cache[scale.data_ptr()] = (scale, compact)
    return compact


def _epoch_tensor(sym_buffer: Any) -> torch.Tensor:
    epoch = getattr(sym_buffer, _EPOCH_ATTR, None)
    if epoch is None:
        is_capturing = getattr(torch.npu, "is_current_stream_capturing", None)
        if is_capturing is not None and is_capturing():
            raise MegaMoeA3NotSupported(
                "first mega_moe_a3 call for this buffer happened during graph capture; "
                "run one eager warm-up call first"
            )
        epoch = torch.zeros(1, dtype=torch.int32, device=sym_buffer.context.device)
        setattr(sym_buffer, _EPOCH_ATTR, epoch)
    return epoch


def _check(
    x,
    topk_ids,
    topk_weights,
    l1_weights,
    l2_weights,
    sym_buffer,
    l1_weights_sf,
    l2_weights_sf,
    l1_bias,
    l2_bias,
    activation,
    activation_clamp,
    activation_params,
):
    """Raises MegaMoeA3NotSupported; returns (configuration key, activation arguments, intermediate size)."""

    if not hasattr(torch.ops.npu, _NATIVE_OP):
        raise MegaMoeA3NotSupported(
            "torch.ops.npu.mega_moe_a3 is not built into this wheel"
        )
    if l1_bias is not None or l2_bias is not None:
        raise MegaMoeA3NotSupported(
            "only int8 weights without compensation bias are supported"
        )
    if not isinstance(l1_weights, (list, tuple)) or not isinstance(
        l2_weights, (list, tuple)
    ):
        raise MegaMoeA3NotSupported("weights must be per-expert lists")
    cap, hidden = int(x.shape[0]), int(x.shape[1])
    experts = len(l1_weights)
    topk = int(topk_ids.shape[1])
    if (
        experts == 0
        or len(l2_weights) != experts
        or x.dim() != 2
        or x.dtype != torch.bfloat16
    ):
        raise MegaMoeA3NotSupported(
            "x must be bf16 [tokens, hidden] with non-empty weight lists"
        )
    inter = int(l2_weights[0].shape[0])
    ep_size = int(getattr(sym_buffer, "ep_world_size", 0))
    num_experts = int(getattr(sym_buffer, "num_experts", 0))
    win_size = int(getattr(sym_buffer, "ccl_buffer_size", 0))
    if getattr(sym_buffer, "num_max_tokens_per_rank", cap) != cap:
        raise MegaMoeA3NotSupported("x rows differ from the buffer capacity")
    if (
        cap < 1
        or cap > MAX_CAPACITY
        or hidden > MAX_HIDDEN
        or hidden % 256 != 0
        or inter % 256 != 0
        or inter > hidden
        or ep_size < 2
        or num_experts != experts * ep_size
        or num_experts % 8 != 0
        or ep_size * num_experts * 4 > MAX_COUNTS_BYTES
        or win_size <= 0
    ):
        raise MegaMoeA3NotSupported("shape outside the native kernel's limits")
    needed = window_bytes(cap, ep_size, topk, hidden, num_experts)
    if needed > win_size:
        raise MegaMoeA3NotSupported(
            f"the symmetric window is {win_size} bytes, the kernel needs {needed}"
        )
    code, clamp, alpha, beta = _activation_args(
        activation, activation_clamp, activation_params
    )
    # Mirrors the host tiling: alpha is situ's beta or swigluoai's alpha and must be
    # positive there; the swiglu variants pass 0 because they use neither parameter.
    if code in (ACT_SITU, ACT_SWIGLU_OAI) and (alpha <= 0.0 or beta < 0.0):
        raise MegaMoeA3NotSupported(
            f"invalid activation parameters alpha={alpha}, beta={beta}"
        )
    if (
        l1_weights_sf is None
        or l2_weights_sf is None
        or len(l1_weights_sf) != experts
        or len(l2_weights_sf) != experts
    ):
        raise MegaMoeA3NotSupported(
            "int8 weights need one per-channel scale list per stage"
        )
    for expert in range(experts):
        w13, w2 = l1_weights[expert], l2_weights[expert]
        if w13.dtype != torch.int8 or w2.dtype != torch.int8:
            raise MegaMoeA3NotSupported("only int8 expert weights are supported")
        if tuple(w13.shape) != (hidden, 2 * inter) or tuple(w2.shape) != (
            inter,
            hidden,
        ):
            raise MegaMoeA3NotSupported("expert weight shapes are inconsistent")
    return (code, clamp, alpha, beta), inter


def _config_key(
    x,
    l1_weights,
    l2_weights,
    sym_buffer,
    topk_ids,
    activation,
    activation_clamp,
    activation_params,
) -> tuple:
    """Identifies one kernel configuration from raw values; identical on every rank, never raises."""

    def shape(tensor, index):
        try:
            return int(tensor.shape[index])
        except (IndexError, TypeError, AttributeError):
            return -1

    first1 = (
        l1_weights[0] if isinstance(l1_weights, (list, tuple)) and l1_weights else None
    )
    first2 = (
        l2_weights[0] if isinstance(l2_weights, (list, tuple)) and l2_weights else None
    )
    try:
        code, clamp, alpha, beta = _activation_args(
            activation, activation_clamp, activation_params
        )
    except Exception:  # noqa: BLE001 - the key only has to be identical everywhere
        code, clamp, alpha, beta = -1, 0.0, 0.0, 0.0
    return (
        shape(x, 0),
        shape(x, 1),
        len(l1_weights) if isinstance(l1_weights, (list, tuple)) else -1,
        shape(first1, 0) if first1 is not None else -1,
        shape(first1, 1) if first1 is not None else -1,
        shape(first2, 1) if first2 is not None else -1,
        shape(topk_ids, 1),
        int(getattr(sym_buffer, "ep_world_size", -1) or -1),
        int(getattr(sym_buffer, "num_experts", -1) or -1),
        int(getattr(sym_buffer, "ccl_buffer_size", -1) or -1),
        int(getattr(sym_buffer, "num_max_tokens_per_rank", -1) or -1),
        code,
        clamp,
        alpha,
        beta,
    )


def _agreed_native(key: tuple, local_ok: bool, group: Any) -> bool:
    """Every rank of the communicator takes the same path for one configuration.

    A host-side rejection on a single rank would leave the other ranks waiting
    inside the collective, so the ranks agree with one all-reduce before the
    first native call of a configuration; the result is cached per rank.
    """

    decision = _decision_cache.get(key)
    if decision is None:
        flag = torch.tensor(
            [0 if local_ok else 1], dtype=torch.int32, device=torch.npu.current_device()
        )
        torch.distributed.all_reduce(
            flag, op=torch.distributed.ReduceOp.MAX, group=group
        )
        decision = int(flag.item()) == 0
        _decision_cache[key] = decision
    return decision


def run(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    l1_weights: list[torch.Tensor],
    l2_weights: list[torch.Tensor],
    sym_buffer: Any,
    *,
    l1_weights_sf: Optional[list[torch.Tensor]],
    l2_weights_sf: Optional[list[torch.Tensor]],
    l1_bias: Any,
    l2_bias: Any,
    x_active_mask: Optional[torch.Tensor],
    activation: str = "swiglu",
    activation_clamp: Optional[float] = None,
    activation_params: Optional[dict] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    key = _config_key(
        x,
        l1_weights,
        l2_weights,
        sym_buffer,
        topk_ids,
        activation,
        activation_clamp,
        activation_params,
    )
    group = getattr(sym_buffer, "group", None)
    local_ok, reason, act, inter = True, "", None, 0
    try:
        act, inter = _check(
            x,
            topk_ids,
            topk_weights,
            l1_weights,
            l2_weights,
            sym_buffer,
            l1_weights_sf,
            l2_weights_sf,
            l1_bias,
            l2_bias,
            activation,
            activation_clamp,
            activation_params,
        )
    except MegaMoeA3NotSupported as error:
        local_ok, reason = False, str(error)
    if group is not None and not _agreed_native(key, local_ok, group):
        raise MegaMoeA3NotSupported(
            reason or "another rank of the communicator cannot run the native kernel"
        )
    if not local_ok:
        raise MegaMoeA3NotSupported(reason)
    code, clamp, alpha, beta = act
    scale1 = [_compact_scale(s, 2 * inter) for s in l1_weights_sf]
    scale2 = [_compact_scale(s, int(x.shape[1])) for s in l2_weights_sf]
    cap = int(x.shape[0])
    ep_size = int(getattr(sym_buffer, "ep_world_size"))
    num_experts = int(getattr(sym_buffer, "num_experts"))
    win_size = int(getattr(sym_buffer, "ccl_buffer_size"))

    global _last_phase_cycles
    stage = probe_stage()
    time_out = None
    if timing_enabled() or stage:
        time_out = torch.zeros(
            (PHASE_SLOTS, TIME_STRIDE), dtype=torch.int64, device=x.device
        )
    y, token_nums = torch.ops.npu.mega_moe_a3(
        sym_buffer.context,
        x.contiguous(),
        topk_ids.to(torch.int32).contiguous(),
        topk_weights.to(torch.float32).contiguous(),
        list(l1_weights),
        list(l2_weights),
        scale1,
        scale2,
        x_active_mask,
        _epoch_tensor(sym_buffer),
        time_out,
        num_experts,
        ep_size,
        win_size,
        cap,
        code,
        clamp,
        alpha,
        beta,
        0 if time_out is None else 10 + stage if stage else 1,
    )
    _last_phase_cycles = time_out
    return y, token_nums
