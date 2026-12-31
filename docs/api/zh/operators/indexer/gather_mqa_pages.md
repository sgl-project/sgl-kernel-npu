# gather_mqa_pages

## 芯片支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `triton` | 不支持 | 支持 |
| `torch_native` | 不支持 | 支持 |

## 函数原型

```python
from sgl_kernel_npu.operators.indexer import gather_mqa_pages

def gather_mqa_pages(cache, pages, *, impl="auto"):
    ...
```

## 功能说明

按 `pages` 给出的顺序收集完整的 MXFP4 页。每页先存放 S 行打包的 K，再存放 S 行缩放因子。输出第 `i * S + s` 行对应物理页 `pages[i]` 的第 `s` 个槽位。重复的页号会产生重复的行。原始缓存保持不变。

## 参数与返回值

所有输入张量都应连续，并位于同一张 Ascend 950 NPU 上。

| 参数 | 类型 | 形状 | 数据类型 | 默认值 | 说明与约束 |
| --- | --- | --- | --- | --- | --- |
| `cache` | `torch.Tensor` | `[P, S * 68]` | `uint8` | 必填 | 共 P 个物理页，每页有 S 个槽位，S 为 64 或 128。每个槽位占用 64 字节的 K 和 4 字节的缩放因子。 |
| `pages` | `torch.Tensor` | `[M]` | `int32, int64` | 必填 | 按请求顺序排列的物理页号。调用方须保证所有页号都在 `[0, P)` 内。 |
| `impl` | `str` | — | — | `"auto"` | 仅限关键字参数。`"auto"` 选择 `"triton"`。 |

| 返回值 | 类型 | 形状 | 数据类型 | 说明与约束 |
| --- | --- | --- | --- | --- |
| `keys` | `torch.Tensor` | `[N, 64]` | `uint8` | 元组的第一项。连续存储打包的 K，`N = M * S`。 |
| `scales` | `torch.Tensor` | `[N, 4]` | `uint8` | 元组的第二项。按相同行序连续存储 E8M0 缩放因子。 |

## triton 后端

Triton 将每页的两段数据分别复制到两个输出张量。调用 [prefill_mqa_logits](prefill_mqa_logits.md) 时传入可见区间，排除每个请求末页的未使用槽位。

## torch_native 后端

指定 `impl="torch_native"`，通过 PyTorch 选页和切分操作核对结果。

## 调用示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.indexer import gather_mqa_pages

cache = torch.full((4, 64 * 68), 0x22, dtype=torch.uint8, device="npu")
cache[:, 64 * 64:] = 127
pages = torch.tensor([1, 3, 1, 0], dtype=torch.int32, device="npu")
keys, scales = gather_mqa_pages(cache, pages, impl="auto")
assert keys.shape == (256, 64) and scales.shape == (256, 4)
```
