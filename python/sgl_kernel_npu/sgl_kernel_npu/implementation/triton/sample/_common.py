"""Shared Triton sampling helpers (no dependency on operators layer)."""

from __future__ import annotations

import functools
import math
import re

import torch
import triton
import triton.language as tl

_ACL_DEV_ATTR_NPU_ARCH = 601
_ARCH_ID_ARCH35 = 3510
_SOC_FAMILY_ARCH35 = 260

_STEP_DTYPES = {
    torch.float16: tl.float16,
    torch.bfloat16: tl.bfloat16,
    torch.float32: tl.float32,
}


def _triton_version_lt_33(version: str | None = None) -> bool:
    ver = triton.__version__ if version is None else version
    parts = []
    for token in ver.split(".")[:2]:
        match = re.match(r"(\d+)", token.strip())
        parts.append(int(match.group(1)) if match else 0)
    while len(parts) < 2:
        parts.append(0)
    return tuple(parts) < (3, 3)


_IS_TRITON_LT_33 = _triton_version_lt_33()


def _normalize_device_index(device: int | torch.device | None) -> int:
    if device is None:
        try:
            return int(torch.npu.current_device())
        except Exception:
            return 0
    if isinstance(device, torch.device):
        if device.index is not None:
            return int(device.index)
        try:
            return int(torch.npu.current_device())
        except Exception:
            return 0
    return int(device)


@functools.lru_cache(maxsize=None)
def _is_arch35_for_device(device_index: int) -> bool:
    try:
        import acl

        arch_id, ret = acl.rt.get_device_info(device_index, _ACL_DEV_ATTR_NPU_ARCH)
        if ret == 0:
            return int(arch_id) == _ARCH_ID_ARCH35
    except Exception:
        pass
    try:
        import torch_npu

        with torch_npu.npu.device(device_index):
            soc = int(torch_npu._C._npu_get_soc_version())
        return (soc // 10 * 10) == _SOC_FAMILY_ARCH35
    except Exception:
        return False


def is_arch35(device: int | torch.device | None = None) -> bool:
    """Return True when the target Ascend NPU device belongs to arch35 (e.g. Ascend 950)."""
    return _is_arch35_for_device(_normalize_device_index(device))


def validate_softcap(softcap: float | None) -> float | None:
    """Validate optional logit softcap: None disables; finite positive float enables."""
    if softcap is None:
        return None
    if (
        isinstance(softcap, bool)
        or not isinstance(softcap, (int, float))
        or not math.isfinite(softcap)
        or softcap <= 0
    ):
        raise ValueError(
            "softcap must be None (disabled) or a finite positive number, "
            f"got {softcap!r}"
        )
    return float(softcap)


@triton.jit
def _round_step_dtype(
    value,
    STEP_DTYPE: tl.constexpr,
    BITEXACT_CAST: tl.constexpr = False,
):
    if BITEXACT_CAST and STEP_DTYPE == tl.bfloat16:
        # Triton-Ascend 3.2 folds .to(tl.bfloat16).to(tl.float32) into a no-op;
        # round to nearest-even in uint32 so BF16 ties match torch.add.
        bits = value.to(tl.uint32, bitcast=True)
        rounding_bias = 0x7FFF + ((bits >> 16) & 1)
        rounded = ((bits + rounding_bias) & 0xFFFF0000).to(tl.float32, bitcast=True)
        return tl.where(value == value, rounded, value)
    if BITEXACT_CAST and STEP_DTYPE == tl.float16:
        # Triton-Ascend 3.2 also folds .to(tl.float16).to(tl.float32).
        bits = value.to(tl.uint32, bitcast=True)
        rounding_bias = 0x0FFF + ((bits >> 13) & 1)
        normal = ((bits + rounding_bias) & 0xFFFFE000).to(tl.float32, bitcast=True)
        ax = tl.abs(value)
        sub_mag = (ax + 0.5) - 0.5
        sub = tl.where(value < 0.0, -sub_mag, sub_mag)
        out = tl.where(ax < 6.103515625e-5, sub, normal)
        inf_val = tl.where(value < 0.0, -float("inf"), float("inf"))
        out = tl.where(tl.abs(out) >= 65536.0, inf_val, out)
        return tl.where(value == value, out, value)
    return value.to(STEP_DTYPE).to(tl.float32)
