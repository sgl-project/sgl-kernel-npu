"""DeepGEMM-Ascend kernels built from this SGL Kernel NPU checkout."""

from importlib.metadata import version
from pathlib import Path

import torch
import torch_npu

from . import _C
from ._C import get_num_sms, set_num_sms

__version__ = version("sgl-deepgemm-ascend")
_C.init(__version__, str(Path(__file__).resolve().parent))
__all__ = ["get_num_sms", "set_num_sms"]

if hasattr(_C, "fp8_fp4_mega_moe"):
    from .mega import SymmBuffer, fp8_fp4_mega_moe, transform_weights_for_mega_moe

    __all__ += [
        "SymmBuffer",
        "fp8_fp4_mega_moe",
        "transform_weights_for_mega_moe",
    ]
