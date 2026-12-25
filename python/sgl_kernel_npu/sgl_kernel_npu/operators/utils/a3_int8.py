"""Explicit CANN 9.2 arch22 INT8 provider, separate from the arch35 FP8 ABI."""

from functools import lru_cache

import torch

from .cann import detect_cann_version
from .generation import get_soc_family

A3_INT8_IMPL = "cann_ops_transformer_a3_int8"


@lru_cache(maxsize=1)
def get_a3_int8_ops():
    # The registry gates arch22, which includes both A2 and A3.
    version = detect_cann_version()
    if version != "9.2.0" or get_soc_family() != 250:
        raise RuntimeError(
            f"{A3_INT8_IMPL} requires A3 and CANN 9.2.0 (SDK: {version})"
        )
    from ..._third_party.sgl_ops_transformer_a3_int8 import ops

    return ops


def check_a3_int8_cache(name, cache):
    if cache.dtype != torch.int8 or cache.ndim != 4 or cache.shape[-2:] != (1, 608):
        raise ValueError(f"{name} must be an int8 [pages, page_size, 1, 608] tensor")


def get_a3_int8_mla_ops(quant_mode):
    if quant_mode != 1:
        raise ValueError(f"{A3_INT8_IMPL} attention requires quant_mode=1")
    return get_a3_int8_ops()
