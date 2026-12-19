"""Ascend MegaMoE and shifted mHC for SGLang decode."""

from importlib.metadata import version
from pathlib import Path

# Load PyTorch and the NPU runtime before the extension resolves their symbols.
import torch
import torch_npu

from . import _C
from ._C import get_num_sms, mega_mhc, set_num_sms
from .mega import SymmBuffer, fp8_fp4_mega_moe, transform_weights_for_mega_moe

__all__ = [
    "SymmBuffer",
    "fp8_fp4_mega_moe",
    "get_num_sms",
    "mega_mhc",
    "set_num_sms",
    "transform_weights_for_mega_moe",
]

__version__ = version("sgl-deepgemm-ascend")
_C.init(__version__, str(Path(__file__).resolve().parent))
