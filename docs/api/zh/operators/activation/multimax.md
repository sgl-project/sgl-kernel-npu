# multimax

## 硬件支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `triton` | 支持 | 支持 |
| `torch_native` | 支持 | 支持 |

## 函数原型

默认选项为 `auto`，当前与 `triton` 注册到同一个入口函数。不传 `impl` 或显式传入 `"auto"` 时均使用 Triton。

```python
from sgl_kernel_npu.operators.activation import multimax


def multimax(x, ranges, ts, *, impl="auto"): ...
```

## 功能说明

对 ERNIE 5.5 Flash LM Head 之后的 Logits 应用 MultiMax 分段变换，不执行归一化：

```text
y = x + t0 * relu(r0 - x)
      + t1 * relu(x - r1)
      + t2 * relu(r2 - x)^2
      + t3 * relu(x - r3)^2
```

四个分支都使用原始 `x` 计算，`relu(z) = max(z, 0)`。`ranges` 为四个阈值 `r0..r3`，`ts` 为四个系数 `t0..t3`。

对于 `bfloat16` 输入，每个基本运算的结果先按 bfloat16 精度做 round-to-nearest-even 舍入，再参与下一步，顺序为：

```text
a0 = R(relu(r0 - x))    a1 = R(relu(x - r1))
a2 = R(relu(r2 - x))    a3 = R(relu(x - r3))

y = R(x + R(t0 * a0))
y = R(y + R(t1 * a1))
y = R(y + R(t2 * R(a2 * a2)))
y = R(y + R(t3 * R(a3 * a3)))
```

其中 `R(z)` 表示 FP32 到 BF16 再回到 FP32 的舍入。该链与 SGLang CUDA 实现及 eager 组合写法逐位一致。`float32` 输入不执行上述额外舍入，所有中间结果保持 FP32。

输出张量与 `x` 形状、dtype 一致，不修改输入。支持标量 `()`、空张量及非连续输入；空输入直接返回同形状空张量。

## 参数与返回值

下表描述推荐调用约定和当前实现要求。公开算子在分发前校验张量参数。

| 参数 | 类型 | Shape | Dtype | 默认值 | 描述与约束 |
| --- | --- | --- | --- | --- | --- |
| `x` | `torch.Tensor` | 任意形状，包括标量 `()` 与空张量 | `torch.bfloat16`、`torch.float32` | 必填 | NPU 上的 Logits；支持连续和非连续视图，`torch.strided` 布局由调用方保证。`x` 不是张量时抛出 `TypeError`；非 NPU 设备或其他 dtype 抛出 `ValueError`。 |
| `ranges` | `torch.Tensor` | `(4,)` | `torch.bfloat16` | 必填 | 与 `x` 位于同一 NPU 的连续张量，依次为阈值 `r0, r1, r2, r3`；`torch.strided` 布局由调用方保证。非张量抛出 `TypeError`；其他 dtype、形状、非连续存储或设备抛出 `ValueError`。 |
| `ts` | `torch.Tensor` | `(4,)` | `torch.bfloat16` | 必填 | 与 `x` 位于同一 NPU 的连续张量，依次为系数 `t0, t1, t2, t3`；`torch.strided` 布局由调用方保证。校验错误与 `ranges` 相同。 |
| `impl` | `str` | — | — | `"auto"` | 仅限关键字参数；可选 `"auto"`、`"triton"`、`"torch_native"`。`auto` 选择 Triton。 |

| 返回值 | 类型 | Shape | Dtype | 描述与约束 |
| --- | --- | --- | --- | --- |
| `output` | `torch.Tensor` | 与 `x` 相同 | `x.dtype` | 在 `x.device` 上新分配，不修改输入。空输入返回空张量。Triton 返回连续输出；`torch_native` 从 `x.clone()` 开始，转置等稠密视图保留原 stride，带间隙的视图返回连续张量。 |

非张量参数抛出 `TypeError`；张量参数的 dtype、形状、连续性和设备不满足要求时抛出 `ValueError`。`x`、`ranges` 和 `ts` 的 `torch.strided` 布局要求由调用方保证，不在每次调用时显式校验。

## triton 后端

- 使用单个融合 kernel 完成整个变换；BF16 输入在 kernel 内按上述顺序执行 round-to-nearest-even 舍入，结果与 eager 写法逐位一致。
- 支持非连续 `x`，输出为连续的、与 `x` 同形状同 dtype 的张量。
- 空输入直接返回同形状空张量，不启动 kernel。

## torch_native 后端

- 使用 PyTorch 的 `relu`、乘、加和平方的 eager 组合实现；BF16 张量运算会在每个基本运算后自然舍入到 BF16，作为独立参考实现。
- 不调用 Triton kernel。
- 从 `x.clone()` 开始；转置等稠密非连续视图保留原 stride，带间隙的视图返回连续张量。

## 调用示例

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.activation import multimax

x = torch.randn(4, 32768, dtype=torch.bfloat16, device="npu")
ranges = torch.tensor([-2.0, 1.0, -1.0, 2.0], dtype=torch.bfloat16, device="npu")
ts = torch.tensor([0.5, -0.25, 0.75, 0.125], dtype=torch.bfloat16, device="npu")

out = multimax(x, ranges, ts)  # auto 选择 triton
ref = multimax(x, ranges, ts, impl="torch_native")
assert torch.equal(out, ref)
```
