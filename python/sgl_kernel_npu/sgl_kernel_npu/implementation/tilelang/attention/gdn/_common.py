"""Shared constants and helpers for TileLang-Ascend GDN kernels."""

import torch

DTYPE_TO_TL = {
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
}


def normalize_activation(activation: str) -> str:
    act = str(activation).lower()
    if act in ("silu", "swish"):
        return "silu"
    if act == "sigmoid":
        return "sigmoid"
    raise ValueError(f"Unsupported GDN output gate activation: {activation!r}")


def device_index_of(tensor: torch.Tensor) -> int:
    return int(tensor.device.index) if tensor.device.index is not None else 0
