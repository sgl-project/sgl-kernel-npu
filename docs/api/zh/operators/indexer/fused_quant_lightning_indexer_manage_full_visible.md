# fused_quant_lightning_indexer_manage_full_visible

## 硬件支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `ascendc` | 不支持 | 未验证 |
| `torch_native` | 不支持 | 支持 |

目标设备为 Ascend 950，3510 wheel 构建及 Meta 调度验证已通过。

## 函数签名

`auto` 选择 `ascendc`。

```python
from sgl_kernel_npu.operators.indexer.fused_quant_lightning_indexer_manage_full_visible import (
    fused_quant_lightning_indexer_manage_full_visible,
)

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

每个候选键的分数等于其 key scale 乘以各头得分之和。每头先对 FP8 查询和键做点积并取正部，再乘以该头的权重和 query scale。LIM 在因果可见范围内按转换为 BF16 的分数排序。

完整参数约定见[算子说明](../../../../../csrc/attention/fused_quant_lightning_indexer_manage/README.md)。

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

AscendC 要求所有张量位于同一张 NPU 上。设请求数为 `B`、查询行数为 `T`，则 `B > 0`、`B ≤ T ≤ 14B` 且 `T ≤ UINT32_MAX`。

- `query` 为连续的 FP8 E4M3FN 张量，形状为 `[T,H,128]`，其中 `H` 为 32 或 64。`query_scale` 为连续的 FP32 张量，形状为 `[T,H]`。BF16 权重 `weights[T,H]` 的头步长为 1，行步长至少为 `H`。
- `key` 为 FP8 E4M3FN 张量，形状为 `[K,128,1,128]`。`key_scale` 为 FP32 张量，形状为 `[K,128,1]`，其中 `K > 0`。块内键的 token 步长为 128、特征步长为 1，缩放因子的 token 步长为 1。两个张量的块步长可以包含填充，分别至少为 16384 和 128 个元素。两个块步长及权重行步长均须能用 `uint32` 表示。
- 所有元数据和输出均为连续的 INT32 张量。块表 `block_table[B,P]` 满足 `1 ≤ P ≤ 16384`。槽位映射表形状为 `[R,128P]`，其中 `3 ≤ R ≤ UINT32_MAX`。请求向量形状为 `[B]`。
- TopK 源 ID 和槽位形状为 `[T,2048]`，计数形状为 `[T]`。请求级缺失源 ID 和槽位形状为 `[B,32768]`，计数形状为 `[B]`。

| 返回值 | 类型 | 说明 |
| --- | --- | --- |
| `None` | `NoneType` | 原地更新 `slot_pool` 以及 TopK 和 miss 输出张量。 |

## ascendc 后端

使用融合 FP8 打分、TopK 和驻留槽位管理的内核。 AscendC 后端在调用方当前 NPU stream 上提交。跨流使用时，调用方须保证访问顺序，并在算子用完张量前保持其底层存储有效。

## torch_native 后端

eager PyTorch 参考实现在 CPU 上计算分数并更新驻留计划。分数相同时采用确定的选择顺序，补齐 token 和替换槽位可与 AscendC 不同，拷贝计划和 slot map 对应同一份分配结果。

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
