"""Shared Triton indexer helpers (no dependency on operators layer)."""

from __future__ import annotations

from functools import lru_cache

_ACL_DEV_ATTR_NPU_ARCH = 601
_ARCH_ID_ARCH22 = 2201
_SOC_FAMILIES_ARCH22 = (220, 250)


@lru_cache(maxsize=1)
def is_arch22() -> bool:
    """Return True when the active Ascend NPU belongs to arch22 (910B/A2/A3)."""
    try:
        import acl

        arch_id, ret = acl.rt.get_device_info(0, _ACL_DEV_ATTR_NPU_ARCH)
        if ret == 0:
            return int(arch_id) == _ARCH_ID_ARCH22
    except Exception:
        pass
    try:
        import torch_npu

        soc = int(torch_npu._C._npu_get_soc_version())
        return (soc // 10 * 10) in _SOC_FAMILIES_ARCH22
    except Exception:
        return False
