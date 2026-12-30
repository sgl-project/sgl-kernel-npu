# qsa_store_cache_rows

## 芯片支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `triton` | 支持 | 支持 |
| `torch_native` | 支持 | 支持 |

## 函数原型

```python
from sgl_kernel_npu.operators.mem_cache import qsa_store_cache_rows

qsa_store_cache_rows(cache, slot_mapping, rows, *, impl="auto")
```

`auto` 默认选择 `triton`。

## 功能说明

将第 i 行写到 cache[s // S, s % S, 0]，s 为对应的一维槽号。行数与槽号数量取较小值。跳过负数和越界槽，其余缓存保持原值。

算子只写入 `slot_mapping` 指定的有效槽，`0` 也是有效槽。**需要保留的结果必须分别写入不同的槽。**

例如，QSA 每 4 个 token 压缩成一个块。三个请求同时 decode 时，图回放会为每个请求写一行。假设调用方为 A 的新块分配了 `33` 号槽，并预留 `0` 号槽作为占位槽（dummy slot）。

| 请求 | 本步后的总长度 | 本步是否凑齐新块 | 写入槽号 |
| --- | --- | --- | --- |
| A | 8 个 token | 是，第 2 块刚好凑齐 | `33` |
| B | 9 个 token | 否，第 3 块只有 1 个 token | `0` |
| C | 10 个 token | 否，第 3 块只有 2 个 token | `0` |

因此，`slot_mapping = [33, 0, 0]`。B 和 C 可以共用 `0` 号槽，因为后续计算不会读取这个槽里的结果。

## 参数与返回值

所有张量位于同一 NPU。

| 参数 | 类型与形状 | 含义与约束 |
| --- | --- | --- |
| `cache` | Tensor [P, S, 1, D] | 非空可写缓存，共 P 页、每页 S 个槽，支持跨步的页。 Triton 支持的行宽 D 最大为 128。 |
| `slot_mapping` | int32/int64 tensor | 按行展开。一次调用中，只有占位槽可以被重复写入。 |
| `rows` | Tensor [N, D] / [N, 1, D] | 与 cache 同 dtype，例如宽度 128 的 BF16 key 或宽度 3 的 int64 坐标。 |
| `impl` | str | 仅限关键字，可选 `"auto"`、`"triton"`、`"torch_native"`。 |

| 返回值 | 含义 |
| --- | --- |
| None | 原地写入 cache。 |

## triton 后端

按目标缓存的页、槽和特征步长写入。

## torch_native 后端

用 PyTorch 索引赋值写入有效槽。

## 调用示例

```python
import torch
from sgl_kernel_npu.operators.mem_cache import qsa_store_cache_rows

cache = torch.zeros(2, 4, 1, 128, device="npu", dtype=torch.bfloat16)
slots = torch.tensor([5, -1], device=cache.device)
rows = cache.new_ones((2, 128))
qsa_store_cache_rows(cache, slots, rows)
assert cache[1, 1, 0, 0].item() == 1
```
