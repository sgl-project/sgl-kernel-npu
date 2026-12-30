# relu2

## 硬件支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `ops-nn` | 支持 | 支持 |
| `torch_native` | 支持 | 支持 |

## 函数签名

省略 `impl` 或传入 `"auto"` 时选择 `"ops-nn"`，不会自动回退。

```python
from sgl_kernel_npu.operators.activation import relu2


def relu2(x, *, impl="auto"): ...
```

## 功能描述

逐元素计算 `max(x, 0) ** 2`。负数置零，非负数平方，NaN 原样传播，输出保持输入 dtype。

SGLang 的 NPU MoE runner 在模型请求 `relu2` 激活时使用此算子。

## 参数与返回值

| 参数 | 类型 | 形状 | dtype | 默认值 | 说明与约束 |
| --- | --- | --- | --- | --- | --- |
| `x` | `torch.Tensor` | 任意形状（含标量和空张量） | `torch.float32`、`torch.float16`、`torch.bfloat16` | 必填 | NPU 上的 `torch.strided` 输入；接受连续和非连续视图。 |
| `impl` | `str` | — | — | `"auto"` | 仅关键字参数；接受 `"auto"`、`"ops-nn"`、`"torch_native"`。`auto` 选择 `ops-nn`。 |

| 返回值 | 类型 | 形状 | dtype | 说明与约束 |
| --- | --- | --- | --- | --- |
| `output` | `torch.Tensor` | 与 `x` 相同 | `x.dtype` | 在 `x.device` 上新分配，不修改输入。空输入返回空张量。`ops-nn` 返回连续张量；`torch_native` 遵循 PyTorch 的输出布局。 |

`ops-nn` 后端在 C++ 侧校验设备与 dtype。

## ops-nn 后端

- 通过 `libopapi.so` 桥接 CANN 内置 `aclnnSquaredRelu` 算子（`torch.ops.npu.relu2`，支持 `arch22` 和 `arch35`）。
- 先将输入转为连续存储并分配连续输出，以规避 `aclnnSquaredRelu` 在非连续输出或部分步进视图上的问题。
- 空输入（`x.numel() == 0`）直接返回新的连续空张量，不启动设备任务。
- 按 `aclnnSquaredReluGetWorkspaceSize` 返回的大小通过 PyTorch NPU 缓存分配器申请 workspace（A3 与 950PR 上非空输入固定为 16 MB）。

## torch_native 后端

- 仅使用 PyTorch 操作，在 FP32 下计算 `relu(x) ** 2` 后转换回 `x.dtype`。
- 支持非连续输入，输出布局遵循 PyTorch 行为。

## 示例

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.activation import relu2

x = torch.tensor([2.0, -4.0], device="npu", dtype=torch.bfloat16)
y = relu2(x)  # auto 选择 ops-nn；[4.0, 0.0]
reference = relu2(x, impl="torch_native")
torch.testing.assert_close(y, reference)
```
