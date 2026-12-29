# SPDX-License-Identifier: Apache-2.0
"""Compatibility import for scripts run from the original FP8 directory."""
import sys
from pathlib import Path

if __package__ and "." in __package__:
    from ..indexer_quant_cache import quant_cache_fp8_
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    try:
        from indexer_quant_cache import quant_cache_fp8_
    finally:
        sys.path.pop(0)

__all__ = ["quant_cache_fp8_"]
