# load_paged_kv_cache

在昇腾 950（arch35）上将分页量化的 DeepSeek-V4.1 KV Cache 分段汇聚并实时反量化为连续 BF16 缓冲区，供 FlashMLA 稀疏 Prefill 使用。

## 接口签名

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

## 参数说明

| 参数 | 类型与形状 | 说明 |
| --- | --- | --- |
| `kv_cache` | `uint8` / `float8_e4m3fn` `[num_blocks, block_size, 1, bytes_per_token]` | 分页量化 KV 缓存 |
| `load_segments` | `int32` `[num_segments, 4]` | 每行 `[src_block_id, src_begin, src_end, dst_offset]`，`src_block_id == -1` 写零 |
| `total_k` | `int` | 输出总行数 |
| `out` | 可选 `bfloat16` `[total_k, 512]` | 预分配连续 BF16 输出缓冲区 |
| `kv_format` | `str` | `"auto"`、`"mxfp8_bf16"`（544B）、`"mxfp4_bf16"`（320B）、`"mxfp8_ue8m0"`（528B）或 `"mxfp4_e4m3"`（288B） |
| `impl` | `str` | `"auto"`（arch35 选择 `tilelang`）、`"tilelang"` 或 `"torch_native"` |
