# fused_norm_rope_cast_store_kvcache

## Hardware support

| impl | arch22 | arch35 |
| --- | --- | --- |
| `tilelang` | Unsupported | Supported |
| `torch_native` | Unsupported | Supported |

`impl="auto"` prefers `tilelang` on arch35 when the TileLang-Ascend toolchain is ready, and falls back to `torch_native` when TileLang is unavailable or disabled with `SGL_NPU_DISABLE_TILELANG=1`. On arch22, all implementations raise `UnsupportedGenerationError`. Tests require arch35 with CANN 9.3.x.

## Signature

```python
from sgl_kernel_npu.operators.mem_cache import (
    CastArgs,
    ContiguousOutArgs,
    KVCacheFormat,
    KVCacheOutArgs,
    NormArgs,
    RopeArgs,
    fused_norm_rope_cast_store_kvcache,
)


def fused_norm_rope_cast_store_kvcache(
    x,
    norm_args=None,
    rope_args=None,
    cast_args=None,
    out_args=None,
    *,
    impl="auto",
):
    ...
```

The optional `norm_args`, `rope_args`, `cast_args`, and `out_args` use publicly exported structured types:

- `NormArgs(weight, eps=1e-6)`: RMSNorm BF16 weight `[head_dim]` and epsilon.
- `RopeArgs(positions, cos_sin_cache, rotary_dim, is_neox, offset=None, conjugate=False, round_coefficients=False)`: `positions` is `[num_tokens]` INT32/INT64 and `cos_sin_cache` is `[max_position, rotary_dim]` FP32; `offset=None` resolves to `head_dim - rotary_dim`.
- `CastArgs(fmt, num_per_channels, round_sf=True, sf_format="ue8m0", cast_back=False, native_mx_ceil=False)`: `fmt` is `e4m3` or `e2m1`.
- `ContiguousOutArgs(out=None, sf=None)`: preallocated contiguous outputs.
- `KVCacheOutArgs(kv_cache, slot_mapping, out=None, out_stage="transform", layout=None)`: paged-cache store plus optional BF16 intermediate output.

## Description

Fuses optional RMSNorm, RoPE, per-channel FP8/FP4 quantization, and paged KV-cache storage into one kernel call. Stages meet at BF16 rounding boundaries. Without quantization the result is BF16; with dense quantization it is `(quantized, sf)`; with `KVCacheOutArgs` and no `out` only the cache is written and `None` is returned.

With `KVCacheOutArgs`, `num_heads == 1` is required and `cast_args` must match the cache layout. `out_stage` is one of `norm`, `transform`, or `cast_back`, where `cast_back` supports only `e4m3`. A `slot_mapping` entry of `-1` skips that token. Supported cache layouts are main/SWA `e4m3 + ue8m0`, main `e2m1 + e4m3`, and index `e2m1 + ue8m0`.

## Parameters and return value

All tensors must be on the same NPU device. `x` is BF16 `[num_tokens, num_heads, head_dim]` or `[num_tokens, head_dim]` with a contiguous last dimension and head/token strides that are multiples of 16; `head_dim` is 128 or 512, `rotary_dim` is 64 or 128, and `rope_offset + rotary_dim == head_dim`.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `x` | Tensor | Required | BF16 2D or 3D input, contiguous last dimension, head/token strides multiple of 16. |
| `norm_args` | NormArgs | `None` | Optional RMSNorm weight and epsilon. |
| `rope_args` | RopeArgs | `None` | Optional RoPE positions, cos/sin cache, and rotation settings. |
| `cast_args` | CastArgs | `None` | Optional per-channel FP8/FP4 quantization settings. |
| `out_args` | Tensor / ContiguousOutArgs / KVCacheOutArgs | `None` | Optional preallocated output or paged-cache store description. |
| `impl` | str | `"auto"` | Keyword-only: `auto`, `tilelang`, or `torch_native`. |

Quantization constraints: `e2m1` supports `(num_per_channels=16, round_sf=False, sf_format="e4m3")` or `(num_per_channels=32, round_sf=True, sf_format="ue8m0")`; `e4m3` supports `num_per_channels in (32, 64, 128)` and `sf_format in ("ue8m0", "fp32")`, with `round_sf=True` required for `ue8m0`; `native_mx_ceil` requires `ue8m0`, `round_sf=True`, and group size 32; `cast_back` supports only `e4m3`. UE8M0 scales are returned packed in int16 on Ascend.

| Return | Type | Description |
| --- | --- | --- |
| result | Tensor / (Tensor, Tensor) / None | BF16 when unquantized or with `cast_back`; `(quantized, sf)` for dense quantization; `None` for cache-only stores without `out`. |

## tilelang backend

- Available only on arch35; fuses norm/RoPE/quantization/cache store into one SimdVF kernel, sharing scale packing and cache byte layout with `store_kv_cache`.
- Explicit `impl="tilelang"` raises `UnsupportedGenerationError` on arch22 and `RuntimeError` when the toolchain is unavailable.
- Raises `ValueError` for invalid input shapes, strides, quantization combinations, cache layouts, or output metadata.

## torch_native backend

- Independent pure-PyTorch unfused reference with no `tile_kernels` dependency; available only on arch35.
- Implements the same structured arguments, output stages, and three cache layouts for per-operator accuracy and performance comparison.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.mem_cache import (
    CastArgs,
    NormArgs,
    RopeArgs,
    fused_norm_rope_cast_store_kvcache,
)

n, num_heads, head_dim = 8, 1, 128
x = torch.randn(n, num_heads, head_dim, device="npu", dtype=torch.bfloat16)
weight = torch.randn(head_dim, device="npu", dtype=torch.bfloat16)
positions = torch.arange(n, device="npu", dtype=torch.int32)
cos_sin = torch.randn(64, 64, device="npu", dtype=torch.float32)
out, sf = fused_norm_rope_cast_store_kvcache(
    x,
    NormArgs(weight, eps=1e-6),
    RopeArgs(positions, cos_sin, 64, False),
    CastArgs("e4m3", 32, round_sf=True, sf_format="ue8m0"),
    impl="tilelang",
)
print(out.shape, sf.shape)  # [8, 1, 128], [8, 1, 2]
```
