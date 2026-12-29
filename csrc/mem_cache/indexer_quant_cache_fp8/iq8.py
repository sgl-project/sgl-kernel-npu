# SPDX-License-Identifier: Apache-2.0
"""Experimental direct launch for Ascend 950. Cache is mutated in place."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path

import torch
import torch_npu  # noqa: F401


@lru_cache(maxsize=1)
def _entry():
    lib = ct.CDLL(str(Path(__file__).resolve().parent / "build/libindexer_quant_cache_fp8.so"))
    launch = lib.launch_iq8
    launch.argtypes = [ct.c_void_p] * 4 + [ct.c_uint32] * 4
    launch.restype = ct.c_int
    return launch


def quant_cache_fp8_(packed, x, slots, *, policy=2):
    """Write unique slots in [P,16896] with 128 E4M3 bytes and one FP32 scale per token.

    Negative slots are skipped. Only use on 950 with unrounded dynamic scales.
    policy 0, 1, 2 select scalar-size writes, grouped scales, or grouped scales and keys.
    All tensors must be live on the current stream until the device finishes the writes.
    """
    if packed.device.type != "npu" or x.device != packed.device or slots.device != packed.device:
        raise ValueError("All tensors must be on the same NPU")
    if not (x.is_contiguous() and slots.is_contiguous() and packed.is_contiguous()):
        raise ValueError("Contiguous tensors required")
    if x.dtype != torch.bfloat16 or x.ndim != 2 or x.size(1) != 128:
        raise ValueError("Expected BF16 input [T, 128]")
    if slots.dtype != torch.int32 or slots.shape != (x.size(0),):
        raise ValueError("Expected INT32 slots [T]")
    if packed.dtype != torch.uint8 or packed.ndim != 2 or packed.size(1) != 16896:
        raise ValueError("Expected uint8 packed cache [pages, 16896]")
    if not 0 < packed.size(0) <= 2**24 or x.size(0) >= 2**31 or policy not in (0, 1, 2):
        raise ValueError("Invalid cache size, input size or policy")
    if not x.size(0):
        return
    if packed.data_ptr() % 32 or x.data_ptr() % 32:
        raise ValueError("Cache and input must be 32-byte aligned")
    with torch.npu.device(x.device):
        props = torch.npu.get_device_properties(x.device.index)
        if "950" not in props.name:
            raise ValueError("Only Ascend 950 is supported")
        code = _entry()(torch.npu.current_stream().npu_stream, x.data_ptr(), slots.data_ptr(),
                        packed.data_ptr(), x.size(0), packed.size(0), props.vector_core_num, policy)
        if code:
            raise RuntimeError(f"Kernel launch failed with code {code}")
