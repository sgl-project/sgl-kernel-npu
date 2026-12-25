# load_paged_kv_cache

Gather and dequantize paged DeepSeek-V4.1 quantized KV cache segments into a contiguous BF16 workspace for FlashMLA sparse prefill on Ascend 950 (arch35).

## Signature

```python
from sgl_kernel_npu.operators.mem_cache import load_paged_kv_cache

out = load_paged_kv_cache(
    kv_cache,
    load_segments,
    total_k,
    out=None,
    *,
    kv_format="auto",
    impl="auto",
)
```

## Parameters

| Parameter | Type / Shape | Description |
| --- | --- | --- |
| `kv_cache` | `uint8` / `float8_e4m3fn` `[num_blocks, block_size, 1, bytes_per_token]` | Paged quantized KV pool |
| `load_segments` | `int32` `[num_segments, 4]` | `[src_block_id, src_begin, src_end, dst_offset]` per segment (`src_block_id == -1` zero-fills) |
| `total_k` | `int` | Total logical output rows |
| `out` | optional `bfloat16` `[total_k, 512]` | Pre-allocated contiguous BF16 output buffer |
| `kv_format` | `str` | `"auto"`, `"mxfp8_bf16"` (544B), `"mxfp4_bf16"` (320B), `"mxfp8_ue8m0"` (528B), or `"mxfp4_e4m3"` (288B) |
| `impl` | `str` | `"auto"` (`tilelang` on arch35), `"tilelang"`, or `"torch_native"` |
