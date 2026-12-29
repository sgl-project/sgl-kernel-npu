# load_paged_kv_cache

## Hardware support

| impl | arch22 | arch35 |
| --- | --- | --- |
| `tilelang` | Unsupported | Supported |
| `torch_native` | Unsupported | Supported |

`impl="auto"` prefers `tilelang` on arch35 when the TileLang-Ascend toolchain is ready, and falls back to `torch_native` when TileLang is unavailable or disabled with `SGL_NPU_DISABLE_TILELANG=1`. On arch22, all implementations raise `UnsupportedGenerationError`. Tests require arch35 with CANN 9.3.x.

## Signature

```python
from sgl_kernel_npu.operators.mem_cache import load_paged_kv_cache


def load_paged_kv_cache(
    kv_cache,
    load_segments,
    total_k,
    out=None,
    *,
    layout=None,
    sf_format=None,
    impl="auto",
):
    ...
```

## Description

Loads compact output from a paged KV cache using physical block ranges. Each `load_segments` row is `[src_block_id, src_begin, src_end, dst_offset]`; ranges with `src_block_id == -1` produce zeros, and output ranges must not overlap. `total_k` specifies the number of logical output tokens.

Main/SWA layouts dequantize to BF16 and return `KVCacheTensors(quantized_data=None, sf_data=None, bf16_data=...)`; index layouts return compact quantized data and packed scales with `bf16_data=None`. For main/SWA layouts an optional preallocated BF16 `out` is reused as the result storage; an empty segment list leaves `out` unchanged.

## Parameters and return value

All tensors must be on the same NPU device.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `kv_cache` | Tensor | Required | Uint8 paged cache `[num_blocks, block_size, 1, bytes_per_token]`; the token width infers the layout. |
| `load_segments` | Tensor | Required | Contiguous int32 `[num_segments, 4]` rows of `[src_block_id, src_begin, src_end, dst_offset]`; `src_block_id == -1` writes zeros. |
| `total_k` | int | Required | Number of logical output tokens; must be nonnegative. |
| `out` | Tensor | `None` | Optional contiguous BF16 `[total_k, num_elements]` destination, valid only for layouts that dequantize to BF16. |
| `layout` | KVCacheFormat | `None` | Optional explicit cache layout; inferred from `kv_cache` when omitted. |
| `sf_format` | str | `None` | Optional `"ue8m0"` or `"e4m3"`, used only to disambiguate layout inference. |
| `impl` | str | `"auto"` | Keyword-only: `auto`, `tilelang`, or `torch_native`. |

| Return | Type | Description |
| --- | --- | --- |
| result | KVCacheTensors | NamedTuple `(quantized_data, sf_data, bf16_data)`; main/SWA layouts populate `bf16_data`, index layouts populate `quantized_data` and `sf_data`. |

## tilelang backend

- Available only on arch35; generates load/dequantize or copy kernels per layout and segment pattern.
- Supports NPU graph capture and replay after in-place cache or segment updates.
- Explicit `impl="tilelang"` raises `UnsupportedGenerationError` on arch22 and `RuntimeError` when the toolchain is unavailable.
- Invalid metadata (negative `total_k`, malformed segments, cache/`out` mismatches, etc.) raises `ValueError`.

## torch_native backend

- Independent pure-PyTorch reference with no `tile_kernels` dependency; available only on arch35.
- Returns the same `KVCacheTensors` structure for accuracy and performance comparison.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.implementation.utils.kv_cache_layout import (
    V41_FORMAT,
    alloc_kv_cache,
)
from sgl_kernel_npu.operators.mem_cache import (
    load_paged_kv_cache,
    store_kv_cache,
)

cache = alloc_kv_cache(V41_FORMAT, 2, 64, device="npu")
kv = torch.randn(4, 512, device="npu", dtype=torch.bfloat16)
slots = torch.tensor([0, 1, 64, 65], device="npu", dtype=torch.int32)
store_kv_cache(kv, cache, slots, layout=V41_FORMAT)
segments = torch.tensor([[0, 0, 4, 0]], device="npu", dtype=torch.int32)
loaded = load_paged_kv_cache(cache, segments, 4, layout=V41_FORMAT)
print(loaded.bf16_data.shape)  # [4, 512]
```
