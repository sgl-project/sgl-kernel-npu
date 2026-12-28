# SPDX-License-Identifier: Apache-2.0
# Source: deepseek-ai/DeepInfer@70081482, tilelang_ops/fused_transform.py.
"""Structured argument types shared by fused transform kernels and references."""

from dataclasses import dataclass
from typing import Literal

import torch

from .kv_cache_layout import KVCacheFormat, resolve_kv_cache_layout

CastScaleFormat = Literal["ue8m0", "e4m3", "fp32"]


@dataclass(frozen=True)
class NormArgs:
    """RMSNorm parameters for the last dimension."""

    weight: torch.Tensor
    eps: float = 1e-6


@dataclass(frozen=True)
class RopeArgs:
    """RoPE parameters; rotary_dim values start at offset.

    ``round_coefficients`` rounds the FP32 cos/sin coefficients to BF16 before
    rotation, matching the legacy NPU RoPE path.
    """

    positions: torch.Tensor
    cos_sin_cache: torch.Tensor
    rotary_dim: int
    is_neox: bool
    offset: int | None = None
    conjugate: bool = False
    round_coefficients: bool = False


@dataclass(frozen=True)
class CastArgs:
    """Per-channel quantization parameters.

    fmt is e4m3 FP8 or packed e2m1 FP4. UE8M0 scales are returned packed
    in PLATFORM.fp8_sf_type (int16 on Ascend). E4M3 and FP32 scales are
    returned directly. E4M3 uses its own FP8 narrowing, so it does not use the
    UE8M0 power-of-two rounding selected by ``round_sf``. ``native_mx_ceil``
    selects the native CEIL MXFP8 scale path for UE8M0 group-32 e4m3 casts.
    cast_back returns the quantized round-trip in bf16.
    """

    fmt: Literal["e4m3", "e2m1"]
    num_per_channels: int
    round_sf: bool = True
    sf_format: CastScaleFormat = "ue8m0"
    cast_back: bool = False
    native_mx_ceil: bool = False

    @classmethod
    def from_cache_format(cls, layout: KVCacheFormat) -> "CastArgs":
        return cls(
            layout.quantized_dtype,
            layout.elements_per_sf,
            round_sf=layout.sf_format == "ue8m0",
            sf_format=layout.sf_format,
        )


@dataclass(frozen=True)
class ContiguousOutArgs:
    out: torch.Tensor | None = None
    sf: torch.Tensor | None = None


@dataclass(frozen=True)
class KVCacheOutArgs:
    kv_cache: torch.Tensor
    slot_mapping: torch.Tensor
    out: torch.Tensor | None = None
    out_stage: Literal["norm", "transform", "cast_back"] = "transform"
    layout: KVCacheFormat | None = None


def resolve_cache_layout(out: KVCacheOutArgs, head_dim: int) -> KVCacheFormat:
    """Resolve and validate the cache layout for a fused transform output."""
    layout = resolve_kv_cache_layout(out.kv_cache, out.layout)
    if layout.num_elements != head_dim:
        raise ValueError(
            f"cache layout {layout.note} holds {layout.num_elements} elements "
            f"per token, expected head_dim={head_dim}"
        )
    return layout


def validate_cache_cast(layout: KVCacheFormat, cast: CastArgs) -> None:
    """Check that CastArgs describes exactly the resolved cache layout."""
    if cast.fmt != layout.quantized_dtype:
        raise ValueError(
            f"cast format {cast.fmt!r} does not match cache format "
            f"{layout.quantized_dtype!r}"
        )
    if cast.num_per_channels != layout.elements_per_sf:
        raise ValueError(
            f"cast num_per_channels {cast.num_per_channels} does not match "
            f"cache elements_per_sf {layout.elements_per_sf}"
        )
    if cast.round_sf != (layout.sf_format != "e4m3"):
        raise ValueError(
            f"cast round_sf={cast.round_sf} is incompatible with cache "
            f"scale format {layout.sf_format!r}"
        )
    if cast.sf_format != layout.sf_format:
        raise ValueError(
            f"cast sf_format {cast.sf_format!r} does not match cache scale "
            f"format {layout.sf_format!r}"
        )


__all__ = [
    "CastArgs",
    "CastScaleFormat",
    "ContiguousOutArgs",
    "KVCacheOutArgs",
    "NormArgs",
    "RopeArgs",
    "resolve_cache_layout",
    "validate_cache_cast",
]
