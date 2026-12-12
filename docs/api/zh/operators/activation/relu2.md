# relu2

## 硬件支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `triton` | 支持 | 支持 |
| `torch_native` | 支持 | 支持 |

## 函数签名

省略 `impl` 或传入 `"auto"` 时选择 `"triton"`，不会自动回退到其他后端。

```python
from sgl_kernel_npu.operators.activation import relu2

def relu2(x, *, impl="auto"):
    ...
```

## 功能说明

逐元素计算 `max(x, 0) ** 2`。负值映射为 0，非负值取平方，输出保持输入的数据类型。NaN 会透传。

SGLang 的 NPU MoE runner 在模型请求 `relu2` 激活时使用这一算子。Nemotron-H 的
非门控 MoE MLP 配置为 `mlp_hidden_act="relu2"`；默认配置中
`moe_intermediate_size=7688`、`hidden_size=4096`，因此算子接收的 grouped gmm1
输出形状为 `[tokens, 7688]`（TP1），TP2 时每个 rank 为 `[tokens, 3844]`。
[查看 Nemotron-H 配置](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/configs/nemotron_h.py)。

## 参数与返回值

| 参数 | 类型 | 形状 | 数据类型 | 默认值 | 说明与约束 |
| --- | --- | --- | --- | --- | --- |
| `x` | `torch.Tensor` | 任意形状，包括标量和空张量 | `torch.float32`、`torch.float16`、`torch.bfloat16` | 必填 | NPU 上的输入，要求 `torch.strided` 布局；支持连续和非连续视图。 |
| `impl` | `str` | — | — | `"auto"` | 仅限关键字；可选 `"auto"`、`"triton"`、`"torch_native"`。`auto` 选择 Triton。 |

| 返回值 | 类型 | 形状 | 数据类型 | 说明与约束 |
| --- | --- | --- | --- | --- |
| `output` | `torch.Tensor` | 与 `x` 相同 | `x.dtype` | 在 `x.device` 上新分配，不修改输入。空输入返回空张量。Triton 返回连续张量；torch_native 的输出布局由 PyTorch 决定。 |

数据类型、布局和设备要求由调用方保证，不在每次调用时显式校验。

## triton 后端

- 将输入转为连续张量后，逐元素计算 ReLU 平方。
- 使用 FP32 计算，结果转回 `x.dtype`。
- 按 2048 元素分块，在向量核上以 grid-stride 方式遍历整个张量。
- 提供推理所需的前向计算；当前 NPU 应与输入所在的 NPU 一致。

## torch_native 后端

- 使用独立的 PyTorch 运算，以 FP32 计算 `relu(x) ** 2`，结果转回 `x.dtype`。
- 支持非连续输入，输出布局由 PyTorch 运算决定。

## 调用示例

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.activation import relu2

x = torch.tensor([2.0, -4.0], device="npu", dtype=torch.bfloat16)
y = relu2(x)  # auto 选择 Triton；[4.0, 0.0]
reference = relu2(x, impl="torch_native")
torch.testing.assert_close(y, reference)
```
