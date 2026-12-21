"""Shared Ascend NPU device query helpers for implementation backends."""

from __future__ import annotations

from functools import lru_cache

import torch

_ACL_DEV_ATTR_CUBE_CORE_NUM = 102
_ACL_DEV_ATTR_VECTOR_CORE_NUM = 201
_ACL_DEV_ATTR_NPU_ARCH = 601
_ARCH_ID_ARCH35 = 3510
_SOC_FAMILY_ARCH35 = 260


@lru_cache(maxsize=None)
def _get_npu_core_counts_cached(device_index: int) -> tuple[int, int]:
    try:
        props = torch.npu.get_device_properties(device_index)
        aic = int(getattr(props, "cube_core_num", 0) or 0)
        aiv = int(getattr(props, "vector_core_num", 0) or 0)
        if aic > 0 and aiv > 0:
            return aic, aiv
    except Exception:
        pass
    try:
        import acl

        aic, ret1 = acl.rt.get_device_info(device_index, _ACL_DEV_ATTR_CUBE_CORE_NUM)
        aiv, ret2 = acl.rt.get_device_info(device_index, _ACL_DEV_ATTR_VECTOR_CORE_NUM)
        if ret1 == 0 and ret2 == 0 and aic > 0 and aiv > 0:
            return int(aic), int(aiv)
    except Exception:
        pass
    raise RuntimeError(
        f"Failed to detect NPU AIC/AIV core counts for device {device_index}."
    )


def get_npu_core_counts(device_index: int | None = None) -> tuple[int, int]:
    """Return ``(num_aicore, num_vectorcore)`` for the target Ascend NPU."""
    if device_index is None:
        device_index = int(torch.npu.current_device())
    return _get_npu_core_counts_cached(int(device_index))


def clear_npu_core_counts_cache() -> None:
    """Clear the cached NPU core-count lookups."""
    _get_npu_core_counts_cached.cache_clear()


def device_index_of(tensor: torch.Tensor) -> int:
    """Return the integer NPU device index for ``tensor``."""
    if tensor.device.index is not None:
        return int(tensor.device.index)
    return int(torch.npu.current_device())


@lru_cache(maxsize=1)
def is_arch35() -> bool:
    """Return True when the process's NPU hardware belongs to arch35 (e.g. Ascend 950).

    Assumes all visible NPU cards in the process share one architecture (matching
    ``operators.utils.generation.get_hardware``). Queries visible device 0 via ACL
    attribute 601, falling back to ``torch_npu._C._npu_get_soc_version()``, and
    caches one result for the process. Failures are not cached.
    """
    try:
        import acl

        arch_id, ret = acl.rt.get_device_info(0, _ACL_DEV_ATTR_NPU_ARCH)
        if ret == 0:
            return int(arch_id) == _ARCH_ID_ARCH35
    except Exception:
        pass
    try:
        import torch_npu

        soc = int(torch_npu._C._npu_get_soc_version())
        return (soc // 10 * 10) == _SOC_FAMILY_ARCH35
    except Exception as error:
        raise RuntimeError(f"Failed to query NPU architecture: {error}") from error
