# store_kv_cache

## Hardware support

| impl | arch22 | arch35 |
| --- | --- | --- |
| `tilelang` | Unsupported | Supported |
| `torch_native` | Unsupported | Supported |

`impl="auto"` prefers `tilelang` on arch35 when the TileLang-Ascend toolchain is ready, and falls back to `torch_native` when TileLang is unavailable or disabled with `SGL_NPU_DISABLE_TILELANG=1`. On arch22, all implementations raise `UnsupportedGenerationError`. Tests require arch35 with CANN 9.3.x.

## Signature

```python
from sgl_kernel_npu.operators.mem_cache import store_kv_cache


def store_kv_cache(
    kv,
    kv_cache,
    slot_mapping,
    *,
    layout=None,
    swa_cu_seqlens=None,
    swa_row_mapping=None,
    impl="auto",
):
    ...
```

## Description

Quantizes BF16 source rows and stores them into a paged KV cache. Supports the three DSV4.1 cache formats: main/SWA `e4m3 + ue8m0`, main `e2m1 + e4m3`, and index `e2m1 + ue8m0`. A `slot_mapping` entry of `-1` skips that row. Optional SWA arguments select physical source rows through the sliding-window tail schedule and CP all-gather rank order.

When `layout` is omitted, the layout is inferred from the `kv_cache` dtype/shape; an explicit `KVCacheFormat` may also be passed. Selected cache slots are updated in place and the function returns `None`.

## Parameters and return value

All tensors must be on the same NPU device.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `kv` | Tensor | Required | BF16 source rows `[kv_rows, ..., num_elements]` whose trailing dimensions flatten to one cache token. |
| `kv_cache` | Tensor | Required | Writable uint8 paged cache `[num_blocks, block_size, 1, bytes_per_token]`; the token width follows the layout. |
| `slot_mapping` | Tensor | Required | Contiguous int32 `[n]` destination slots; `-1` skips the row. |
| `layout` | KVCacheFormat | `None` | Optional explicit cache layout; inferred from `kv_cache` when omitted. |
| `swa_cu_seqlens` | Tensor | `None` | Optional contiguous int32 `[num_seqs + 1]` query boundaries for the SWA tail schedule. |
| `swa_row_mapping` | Tensor | `None` | Optional contiguous int32 `[n]` mapping logical query rows to physical KV rows in CP rank order; requires `swa_cu_seqlens`. |
| `impl` | str | `"auto"` | Keyword-only: `auto`, `tilelang`, or `torch_native`. |

| Return | Type | Description |
| --- | --- | --- |
| result | None | Writes selected cache slots in place. |

## tilelang backend

- Available only on arch35; generates SimdVF quantization and scatter-store kernels per cache layout.
- Explicit `impl="tilelang"` raises `UnsupportedGenerationError` on arch22 and `RuntimeError` when the toolchain is unavailable.
- Raises `ValueError` for metadata that cannot be inferred or does not match the cache layout.

## torch_native backend

- Independent pure-PyTorch reference with no `tile_kernels` dependency; available only on arch35 for accuracy and performance comparison.
- Implements the same three cache layouts and SWA semantics; validates metadata with `ValueError`.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.implementation.utils.kv_cache_layout import (
    V41_FORMAT,
    alloc_kv_cache,
)
from sgl_kernel_npu.operators.mem_cache import store_kv_cache

kv = torch.randn(4, 512, device="npu", dtype=torch.bfloat16)
cache = alloc_kv_cache(V41_FORMAT, 2, 64, device="npu")
slots = torch.tensor([0, 1, -1, 64], device="npu", dtype=torch.int32)
store_kv_cache(kv, cache, slots, layout=V41_FORMAT)
```
