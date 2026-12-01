# fused_lightning_indexer_manage

## 硬件支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `ascendc` | 支持 | 不支持 |
| `torch_native` | 支持 | 不支持 |

## 接口

```python
from sgl_kernel_npu.operators.indexer import fused_lightning_indexer_manage
```

```python
def fused_lightning_indexer_manage(
    index_weights, query, index_key_cache, index_block_table,
    actual_seq_lengths_query, actual_seq_lengths_key, offload_seq_lengths_key,
    num_cache_tokens, request_state, req_pool_entries, cache_slots_pool,
    topk_src_ids, topk_dst_slots, topk_miss_counts, miss_src_ids,
    miss_dst_slots, miss_counts, full_visible=False, *, impl="auto",
) -> None:
    ...
```

## 说明

LIM 将 Lightning Indexer 打分和 TopK 选择与常驻 KV 缓存管理融合，用于稀疏解码和推测验证。
它将选中的源位置、对应的目标槽位和每个请求的搬运计划写入调用方提供的缓冲区，并原地更新持久的源位置到槽位映射。

[Lightning Indexer](lightning_indexer.md) 返回选中的位置和可选的分数。LIM 沿用相同的打分规则。
对于包含多个查询 token 的卸载请求，默认从稳定前缀中选取 TopK。启用 full-visible 后可纳入当前 token，
并按每个查询的因果可见范围打分。调用方根据 LIM 的计划搬运 KV，并单独执行稀疏注意力。

## 参数及返回值

| 参数 | 约定 |
| --- | --- |
| `index_weights`、`query`、`index_key_cache` | FP16 或 BF16 张量，形状分别为 `[T, H]`、`[T, H, 128]`、`[P, 128, 1, 128]`。 |
| `index_block_table` | 索引 K 的页表，int32 `[B, L]`。 |
| `actual_seq_lengths_query`、`actual_seq_lengths_key`、`offload_seq_lengths_key` | int32 `[B]`，分别是累计查询结束位置、实际键长度和卸载请求的候选键长度。 |
| `num_cache_tokens`、`request_state`、`req_pool_entries` | int32 `[B]`，分别是常驻容量、请求状态和持久槽映射的行号。 |
| `cache_slots_pool` | 原地更新的 int32 `[R, S]` 编码槽映射。 |
| `topk_src_ids`、`topk_dst_slots`、`topk_miss_counts` | 原地写入的查询计划，形状为 `[T, 2048]`、`[T, 2048]`、`[T]`，均为 int32。 |
| `miss_src_ids`、`miss_dst_slots`、`miss_counts` | 原地写入的请求搬运计划，形状为 `[B, 32768]`、`[B, 32768]`、`[B]`，均为 int32。 |
| `full_visible` | 在传入的候选范围内按各查询的因果可见范围选取 TopK。将 offload 长度设为实际键长度即可纳入当前 token，默认 `False`。 |

`T` 是打包后的查询 token 数，`H` 是索引头数，`P` 是索引 K 页数，`B` 是请求数。
张量位于同一 NPU 且连续。返回值为 `None`。算子约定与测试命令见 [native 文档](../../../../../csrc/indexer/fused_lightning_indexer_manage/README.md)。

## ascendc 后端

arch22 上的默认实现使用 wheel 内置的 LIM 绑定，支持 NPU 图回放。

## torch_native 后端

使用 `impl="torch_native"` 可以用相同的输出缓冲验证因果 TopK、冷填充、驱逐和当前槽位刷新。参考实现使用 FP32 打分，平分的候选顺序可能与 Ascend C 不同。该后端用于 eager 正确性检查，NPU 图回放使用 `ascendc`。

## 可运行示例

```python
import torch
import torch_npu
import sgl_kernel_npu
from sgl_kernel_npu.operators.indexer import fused_lightning_indexer_manage

def main():
    torch.npu.set_device(0)
    device, dtype = "npu:0", torch.bfloat16
    batch, heads, source_capacity = 1, 32, 8320
    weights = torch.full((batch, heads), 1 / heads, dtype=dtype, device=device)
    query = torch.zeros((batch, heads, 128), dtype=dtype, device=device)
    query[..., 0] = 1
    keys = torch.zeros((source_capacity // 128, 128, 1, 128), dtype=dtype, device=device)
    keys.view(-1, 128)[:, 0] = -8
    keys.view(-1, 128)[:2048, 0] = 8
    table = torch.arange(source_capacity // 128, dtype=torch.int32, device=device).view(1, -1)
    def vec(value):
        return torch.tensor([value], dtype=torch.int32, device=device)
    pool = torch.full((batch, source_capacity), -1, dtype=torch.int32, device=device)
    ids = torch.empty((batch, 2048), dtype=torch.int32, device=device)
    slots = torch.empty_like(ids)
    miss_src = torch.empty((batch, 32768), dtype=torch.int32, device=device)
    miss_dst = torch.empty_like(miss_src)
    miss_counts = vec(0)
    fused_lightning_indexer_manage(
        weights, query, keys, table, vec(1), vec(8193), vec(8192), vec(4096),
        vec(-2), vec(0), pool, ids, slots, vec(0), miss_src, miss_dst, miss_counts,
    )
    torch.npu.synchronize()
    assert torch.equal(ids.cpu().sort().values[0], torch.arange(2048, dtype=torch.int32))
    assert int(miss_counts.cpu()[0]) == 4096  # Cold fill populates the full resident capacity.

if __name__ == "__main__":
    main()
```
