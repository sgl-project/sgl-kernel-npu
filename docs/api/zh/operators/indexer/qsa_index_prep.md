# qsa_index_q_norm_rope_store / qsa_index_k_compress_store / qsa_logical_to_physical

## 硬件支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `triton` | 支持 | 支持 |
| `torch_native` | 支持 | 支持 |

## 接口签名

```python
from sgl_kernel_npu.operators.indexer import (
    qsa_index_q_norm_rope_store,
    qsa_index_k_compress_store,
    qsa_logical_to_physical,
)

def qsa_index_q_norm_rope_store(
    qk,
    positions,
    cos_sin_cache,
    axis_map,
    weight,
    cache_loc,
    key_state_buffer,
    rope_position_buffer,
    num_q_heads,
    rotary_dim,
    eps,
    is_neox_style,
    q_heads_padded=None,
    out_dtype=None,
    *,
    impl="auto",
):
    ...

def qsa_index_k_compress_store(
    key_state_buffer,
    group_locs,
    rope_position_buffer,
    cos_sin_cache,
    axis_map,
    weight,
    write_locs,
    compressed_k_buffer,
    compress_ratio,
    rotary_dim,
    eps,
    is_neox_style,
    *,
    impl="auto",
):
    ...

def qsa_logical_to_physical(
    logical_indices,
    sequence_ids,
    sequence_lengths,
    table,
    row_req_pool_indices=None,
    *,
    impl="auto",
):
    ...
```

`auto` 默认路由至 `triton` 实现；`torch_native` 为独立 PyTorch 精度参考实现。

## 功能说明

融合 QSA 稀疏索引预处理与逻辑-物理槽位映射算子，均支持 ACL Graph 捕获且无 Host 同步：

- **`qsa_index_q_norm_rope_store`**：将索引 Q 的 GemmaRMSNorm + 1D/3D (M)RoPE（支持 NeoX 与 interleaved 布局及 `fp32`/`bf16`/`fp16` `cos_sin_cache`）与原始 K/位置写入 pending ring 缓冲区融合；同时支持 `num_q_heads=0`（跳过打分的纯 K 融合写入模式，返回 `[N, 0, D]` 空张量且不读取 `weight`/Q 头）。
- **`qsa_index_k_compress_store`**：将 pending ring gather + FP32 分组均值压缩（每组 `compress_ratio` token）+ GemmaRMSNorm + 1D/3D (M)RoPE + 写入 `compressed_k_buffer` 融合为单次 kernel 启动。
- **`qsa_logical_to_physical`**：带越界保护的逻辑到物理 KV 槽位映射，同时支持 eager `token_slot_table`（`row_req_pool_indices=None`）与图模式 `req_to_token`（传入 `row_req_pool_indices`），越界或负索引输出 `-1`。
