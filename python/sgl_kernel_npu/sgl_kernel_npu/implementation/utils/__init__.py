"""Shared utilities for operator implementation backends."""

from .device_utils import (
    clear_npu_core_counts_cache,
    device_index_of,
    get_npu_core_counts,
    is_arch35,
)

__all__ = [
    "clear_npu_core_counts_cache",
    "device_index_of",
    "get_npu_core_counts",
    "is_arch35",
]
