# fused_quant_lightning_indexer_manage_full_visible

## 硬件支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `ascendc` | 不支持 | 未验证 |
| `torch_native` | 不支持 | 支持 |

目标设备为 Ascend 950，3510 wheel 构建及 Meta 调度验证已通过。

## 函数签名

```python
def fused_quant_lightning_indexer_manage_full_visible(
    query,
    weights,
    key,
    query_scale,
    key_scale,
    block_table,
    query_ends,
    lengths,
    cache_tokens,
    request_state,
    pool_entries,
    slot_pool,
    topk_sources,
    topk_slots,
    topk_miss_counts,
    miss_sources,
    miss_slots,
    miss_counts,
    *,
    impl="auto",
) -> None: ...
```

## 功能

在 Ascend950 上使用 FP8 索引键计算因果 TopK，更新 resident slot map，并为每个请求生成一份拷贝计划。查询采用 TND 布局，索引键每页 128 个 token。算子原地写入 slot map、TopK 和 miss 输出。

`auto` 选择 `ascendc`。`torch_native` 在 CPU 上执行 eager PyTorch 参考实现。分数相同时有确定的选择顺序，补齐 token 和替换槽位可以与设备实现不同。拷贝计划和 slot map 对应同一份分配结果。

完整参数约定见[算子说明](../../../../../csrc/attention/fused_quant_lightning_indexer_manage/README.md)。

AscendC 后端在调用方当前 NPU stream 上提交。跨流使用时，调用方须保证访问顺序，并在算子用完张量前保持其底层存储有效。

## 参数和返回值

| 参数 | 说明 |
| --- | --- |
| `query`, `weights`, `query_scale` | TND FP8 查询、每头权重和查询缩放因子。 |
| `key`, `key_scale`, `block_table` | 页大小为 128 的 FP8 索引键、缩放因子和物理页表。 |
| `query_ends`, `lengths` | 每个请求的累计查询结束位置和最终因果 KV 长度。 |
| `cache_tokens`, `request_state`, `pool_entries` | 每个请求的页对齐容量、驻留状态及映射表行号。 |
| `slot_pool` | 原地更新的 INT32 源行到槽位映射，图回放期间须保持有效。 |
| `topk_sources`, `topk_slots`, `topk_miss_counts` | 每个查询的 TopK 源 ID、HBM 槽位及普通缺失计数。 |
| `miss_sources`, `miss_slots`, `miss_counts` | 每个请求的复制计划及有效条目数，包含需刷新的当前驻留行。 |
| `impl` | 后端选择，默认 auto。 |

AscendC 要求查询为连续的 FP8 E4M3FN 张量，TND 形状为 [T,H,128]，H 为 32 或 64。B 个请求须满足 B ≤ T ≤ 14B。权重为 BF16，缩放因子为 FP32。元数据和输出为查询设备上的连续 INT32 张量。

返回 `None`，原地更新调用方提供的输出张量。

## 示例

```python
import torch

from sgl_kernel_npu.operators.indexer.fused_quant_lightning_indexer_manage_full_visible import (
    fused_quant_lightning_indexer_manage_full_visible,
)

impl = "torch_native"  # Use "ascendc" with device="npu" to run the kernel.
device = "cpu"
def ids(values):
    return torch.tensor(values, dtype=torch.int32, device=device)

query = torch.ones((1, 32, 128), device=device).to(torch.float8_e4m3fn)
weights = torch.ones((1, 32), dtype=torch.bfloat16, device=device)
keys = torch.ones((1, 128, 1, 128), device=device).to(torch.float8_e4m3fn)
query_scale = torch.ones((1, 32), device=device)
key_scale = torch.ones((1, 128, 1), device=device)
pool = ids([[-1] * 128] * 3)
topk_sources = ids([[-1] * 2048])
topk_slots = torch.empty_like(topk_sources)
route_misses = ids([0])
miss_sources = ids([[-1] * 32768])
miss_slots = torch.empty_like(miss_sources)
miss_counts = ids([0])
fused_quant_lightning_indexer_manage_full_visible(
    query, weights, keys, query_scale, key_scale, ids([[0]]),
    ids([1]), ids([16]), ids([0]), ids([-3]), ids([1]), pool,
    topk_sources, topk_slots, route_misses, miss_sources, miss_slots, miss_counts,
    impl=impl,
)
assert set(topk_slots[0, :16].tolist()) == set(range(16))
```
