# copy_qsa_fia_output

## 芯片支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `triton` | 支持 | 支持 |
| `torch_native` | 支持 | 支持 |

## 函数原型

```python
from sgl_kernel_npu.operators.attention import copy_qsa_fia_output

copy_qsa_fia_output(result, selected, output, *, impl="auto")
```

`auto` 默认选择 `triton`。

## 功能说明

将 FIA 输出写回批次。selected[t] 为真时写入 result[t]，为假时整行写零，以丢弃空掩码行的占位 token 结果。

## 参数与返回值

所有张量位于同一 NPU。

调用方须保证 `result` 和 `output` 的内存区域不部分重叠。例如，传入 `result=buf[:2]` 和 `output=buf[1:3]` 时，写入 `output[0]` 可能覆盖尚未读取的 `result[1]`。

| 参数 | 类型与形状 | 含义与约束 |
| --- | --- | --- |
| `result` | BF16/FP16 [T, H, D] | 连续的 attention 输出，三维依次为 query、头、特征。 |
| `selected` | bool [T] | build_qsa_fia_mask 返回的连续行标记。 |
| `output` | Tensor [T, H, D] | 与 result 同 dtype 的可写目标，支持各元素互不重叠的跨步视图。 |
| `impl` | str | 仅限关键字，可选 `"auto"`、`"triton"`、`"torch_native"`。 |

| 返回值 | 含义 |
| --- | --- |
| None | 原地写入 output。 |

## triton 后端

在一次调用中复制有效行并清零其余行。

## torch_native 后端

用 torch.where 选择行，再写入 output。

## 调用示例

```python
import torch
from sgl_kernel_npu.operators.attention import copy_qsa_fia_output

result = torch.ones(2, 3, 256, dtype=torch.bfloat16, device="npu")
selected = torch.tensor([True, False], device=result.device)
out = torch.empty_like(result)
copy_qsa_fia_output(result, selected, out)
assert out[:, 0, 0].tolist() == [1, 0]
```
