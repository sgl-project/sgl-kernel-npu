# store_padded_cache_rows

## 硬件支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `triton` | 支持 | 未验证 |
| `torch_native` | 支持 | 未验证 |

## 函数签名

```python
from sgl_kernel_npu.operators.mem_cache import store_padded_cache_rows

store_padded_cache_rows(cache, slots, rows, *, paired_cache=None, impl="auto")
```

## 功能说明

按正槽号向 BF16 缓存写入对应源行。非正槽号表示填充。只有出现填充时才清零主缓存第 0 行，不清空整页。该接口不用于量化缓存，不写入缩放因子。与 `qsa_store_cache_rows` 不同，第 0 行不能保存有效数据。

传入 `paired_cache` 时，每个变更的槽位 `s` 还会更新副本池的 `2*s` 和 `2*s+1` 行，出现填充则清零副本池的前两行。算子不初始化或修复未命中的行。调用方须在写入、导入和重置时维护两池一致性，并自行同步其他流上的读操作。

## 参数与返回值

张量必须位于同一设备，目标缓存与输入数据不得重叠。

| 参数 | 类型与形状 | 说明 |
| --- | --- | --- |
| `cache` | BF16 `[capacity, width]` | 连续可写，容量至少为 1，行宽为 1 到 1024。 |
| `slots` | int32 或 int64 `[tokens]` | 连续向量。正槽号必须唯一且小于容量，由调用方保证，主机端不读取槽值。 |
| `rows` | BF16 `[tokens, width]` | 最后一维步长为 1，行间允许填充。 |
| `paired_cache` | 可选 BF16 `[2 * capacity, width]` | 同设备的连续可写矩阵，不能与其他参数共享底层存储。 |
| `impl` | str | `auto` 使用 `triton`，`torch_native` 为参考实现。 |

返回 `None`，原地修改传入的缓存。空输入不改变任何缓存。

## triton 实现

使用 64 位目标偏移直接写入有效行。单个程序检查填充并清零所有保留行。启用副本时只读一次源行，写入三个位置。

## torch_native 实现

将填充数据置零、负槽号映射到 0，再通过 `index_copy_` 写入。

## 示例

```python
import torch
from sgl_kernel_npu.operators.mem_cache import store_padded_cache_rows

cache = torch.full((8, 128), -1, dtype=torch.bfloat16, device="npu")
slots = torch.tensor([5, 0, -1], device=cache.device)
store_padded_cache_rows(cache, slots, cache.new_ones((3, 128)))
assert cache[5, 0].item() == 1 and cache[0, 0].item() == 0
```
