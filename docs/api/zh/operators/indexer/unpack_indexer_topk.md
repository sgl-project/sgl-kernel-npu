# unpack_indexer_topk

## 硬件支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `triton` | 支持 | 未验证 |
| `torch_native` | 支持 | 未验证 |

## 函数签名

```python
from sgl_kernel_npu.operators.indexer import unpack_indexer_topk

unpack_indexer_topk(selected, scores, logical, used, *, impl="auto")
```

## 功能说明

从双副本键表的 1024 个带分数偏移中恢复得分最高的 512 个不同逻辑 token。每个 token 有两个相邻且同分的副本。选择器返回的槽位可能乱序，截断处的同分 token 也可能只返回一个副本，因而不能只过滤偶数偏移。先按分数降序排列，再保留每个有效 token 的首次出现。两个副本均未返回的 token 无法恢复。

## 参数及返回值

输入须连续且在同一设备。`logical` 和 `used` 必须来自与打分页表对应的同一次 [compact_indexer_pages](compact_indexer_pages.md) 调用。

| 参数 | 类型与形状 | 含义 |
| --- | --- | --- |
| `selected` | int32 `[rows, 1, 1024]` | 双副本行内偏移，不是物理地址。 |
| `scores` | FP32 `[rows, 1, 1024]` | 对应分数，有效槽位分数须为有限值。 |
| `logical` | int32 `[rows, 2048]` | 逻辑块编号，有效前缀中无重复块。 |
| `used` | int32 `[rows]` | 有效的双副本行数，**不是**非空启动长度。 |
| `impl` | str | `auto` 选择 `triton`，`torch_native` 选择参考实现。 |

返回按得分降序排列的 int32 `[rows, 512]` 逻辑编号，不足部分用 `-1` 填充。同分顺序不保证。不修改输入。

## triton 后端

设备侧 `argsort` 生成分数顺序，再由一个 Triton 核按 token 分组、确定最优名次并查表恢复逻辑编号。

## torch_native 后端

用稳定排序和分散写入选出每个键的最高分副本，再查表恢复逻辑编号。

## 示例

```python
import torch
from sgl_kernel_npu.operators.indexer import unpack_indexer_topk

selected = torch.full((1, 1, 1024), -1, dtype=torch.int32, device="npu")
selected[0, 0, :3] = selected.new_tensor([3, 1, 0])
scores = torch.zeros_like(selected, dtype=torch.float32)
scores[0, 0, :3] = scores.new_tensor([1, 2, 2])
logical = selected.new_zeros((1, 2048))
logical[0, 0] = 7
result = unpack_indexer_topk(selected, scores, logical, selected.new_tensor([4]))
assert result[0, :3].tolist() == [56, 57, -1]
```
