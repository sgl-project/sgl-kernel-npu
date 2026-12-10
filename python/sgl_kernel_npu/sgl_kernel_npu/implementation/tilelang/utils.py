"""Hardware query helpers for TileLang-Ascend kernels."""

from __future__ import annotations

from functools import lru_cache

import torch

from ...operators.utils.generation import Generation, get_hardware


@lru_cache(None)
def get_npu_core_counts(device_index: int = 0) -> tuple[int, int]:
    """Return ``(num_aicore, num_vectorcore)`` for the target Ascend NPU."""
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

        aic, ret1 = acl.rt.get_device_info(device_index, 1)  # AICORE count
        aiv, ret2 = acl.rt.get_device_info(device_index, 2)  # VECTOR count
        if ret1 == 0 and ret2 == 0 and aic > 0 and aiv > 0:
            return int(aic), int(aiv)
    except Exception:
        pass
    try:
        if get_hardware().generation is Generation.ARCH22:
            # Ascend 910B3 / Atlas A2 default (20 AIC / 40 AIV)
            return 20, 40
    except Exception:
        pass
    # Ascend 950PR default (28 AIC / 56 AIV)
    return 28, 56
