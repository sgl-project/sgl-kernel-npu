# fused_weight

## 芯片支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `tilelang` | 不支持 | 支持 |
| `auto` | 支持（使用 `torch_native`） | 支持（BF16 可用时使用 `tilelang`，FP32 使用 `torch_native`） |
| `torch_native` | 支持 | 支持 |

在 arch35（Ascend 950）且已安装的 TileLang 提供 arch35 SimdVF API、输入满足
kernel 布局约束时，`auto` 对 BF16 选择 TileLang-Ascend；FP32 在 `auto` 下
选择更快的 `torch_native`。设置 `SGL_NPU_DISABLE_TILELANG=1` 可让 `auto`
跳过 TileLang 而使用 `torch_native`（显式 `impl="tilelang"` 不受该开关影响）。
显式 `impl="tilelang"` 在 arch35 + TileLang-Ascend 下同时支持 BF16 和 FP32。

## 接口

```python
from sgl_kernel_npu.operators.engram import fused_weight

def fused_weight(weight_hidden, weight_embed, *, impl="auto"):
    ...
```

## 说明

计算两个 Engram gate 权重的逐元素 FP32 乘积：

```text
weight_fused = weight_hidden.float() * weight_embed.float()
```

输出为 FP32，shape 与输入相同，均为 `[hc_mult, hidden_size]`。本算子仅用于推理，
dispatch 前会检查张量元数据。`hidden_size` 为 256 的倍数时，TileLang 使用 256 元素
tile；其他 128 的倍数使用 128 元素 tile。

## 参数

| 名称 | 类型 | 默认值 | 约束 |
| --- | --- | --- | --- |
| `weight_hidden` | Tensor | 必填 | 连续 NPU `[hc_mult, hidden_size]`，BF16 或 FP32；TileLang 要求 `hidden_size % 128 == 0` |
| `weight_embed` | Tensor | 必填 | 与 `weight_hidden` 同 shape、同 dtype、同设备且连续 |
| `impl` | str | `"auto"` | 仅限关键字：`auto`、`tilelang` 或 `torch_native` |

## 返回值

| 名称 | 类型 | 约束 |
| --- | --- | --- |
| `weight_fused` | Tensor | 输入设备上的 FP32 `[hc_mult, hidden_size]` |

## tilelang 后端

使用 Ascend 950 AIV SimdVF kernel，通过 `T.Persistent` 任务切分和三级 UB 流水线
执行。BF16 输入先提升为 FP32 再相乘，FP32 输入直接相乘。显式 `impl="tilelang"`
对不满足约束的输入抛出 `ValueError`，不回退到其他后端。

## torch_native 后端

独立 PyTorch 实现：`weight_hidden.float() * weight_embed.float()`。

## 调用示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.engram import fused_weight

hidden = torch.randn(4, 5120, device="npu", dtype=torch.bfloat16)
embed = torch.randn(4, 5120, device="npu", dtype=torch.bfloat16)
weight = fused_weight(hidden, embed)
```
