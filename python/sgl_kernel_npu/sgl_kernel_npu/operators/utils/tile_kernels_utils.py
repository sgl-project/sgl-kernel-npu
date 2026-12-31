"""Optional TileKernels-Ascend mHC backend discovery for arch35 operators."""

import logging
from functools import lru_cache
from importlib import import_module
from importlib.util import find_spec

logger = logging.getLogger(__name__)


@lru_cache(maxsize=None)
def load_tile_kernels_mhc_op(name):
    """Load an optional TileKernels mHC entry point without raising on absence."""
    try:
        if (
            find_spec("tile_kernels") is None
            or find_spec("tilelang") is None
            or find_spec("tilelang.ascend") is None
        ):
            return None
        op = getattr(import_module("tile_kernels.mhc"), name, None)
    except (ImportError, OSError) as exc:
        logger.warning("Cannot load tile_kernels.mhc.%s: %s", name, exc)
        return None
    return op if callable(op) else None
