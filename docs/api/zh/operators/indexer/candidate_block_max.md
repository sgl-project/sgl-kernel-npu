# candidate_block_max

## 硬件支持

| impl | arch22 | arch35 |
| --- | --- | --- |
| `triton` | 支持 | 不支持 |
| `tilelang` | 不支持 | 支持 |
| `torch_native` | 支持 | 支持 |

默认的 `impl="auto"` 在 arch22 上使用 Triton，在 arch35 上优先使用支持 SimdVF 的 TileLang-Ascend；若 arch35 上 TileLang 不可用或已禁用，则回退到 `torch_native`。

## 函数签名

`candidate_block_max(logits, lengths, block_size, *, impl="auto") -> (scores, counts)`

## 功能说明

为 C1 筛选候选块时，按行计算每个可见块的最大分数。最后一个可见块的分数固定为正无穷，即使该块恰好填满也要保留。更早的块最多取 BF16 的最大有限值。长度为零的行没有有效分数。

## 参数

| 名称 | 类型 | 形状 | 数据类型 | 默认值 | 说明 |
| --- | --- | --- | --- | --- | --- |
| `logits` | torch.Tensor | [R, W] | BF16 | 必填 | NPU 张量，行内连续，行间允许有间隔。 |
| `lengths` | torch.Tensor | [R] | INT32 | 必填 | 同一张 NPU 上的连续张量。调用方须保证每行长度在 [0, W] 内。 |
| `block_size` | int | — | — | 必填 | 8 或 16 |
| `impl` | str | — | — | `"auto"` | 仅限关键字传参，也可指定 `triton`、`tilelang` 或 `torch_native`。 |

## 返回值

| 名称 | 类型 | 形状 | 数据类型 | 说明 |
| --- | --- | --- | --- | --- |
| `scores` | torch.Tensor | [R, P] | BF16 | P 为 ceil(W / block_size) 向上对齐到 512 的倍数，保证行跨度为 1024 字节的整数倍。 |
| `counts` | torch.Tensor | [R] | INT32 | TopK 筛选前的有效块数，等于 ceil(lengths / block_size)。 |

两个输出都在输入设备上。每行只读取 `scores[r, :counts[r]]`。调用 TopK 时传入 `counts` 限制每行的读取范围，其余位置可能保留上一次图回放的数据。

## tilelang

图捕获前设置 `SGL_NPU_DISABLE_TILELANG=1` 可禁用 TileLang。显式指定 `tilelang` 时，环境不可用会报错。编译和执行错误会直接抛出。

## torch_native

在同一张 NPU 上使用 PyTorch 计算，可显式指定该实现对比精度和性能。

## 示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.indexer import candidate_block_max

logits = torch.arange(24, device="npu").to(torch.bfloat16).reshape(1, 24)
lengths = torch.tensor([16], dtype=torch.int32, device="npu")
scores, counts = candidate_block_max(logits, lengths, 8)
# counts = [2], scores[0, :2] = [7, +inf]
```
