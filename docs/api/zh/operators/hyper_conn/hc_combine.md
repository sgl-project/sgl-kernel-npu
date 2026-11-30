# hc_combine

## 硬件支持

| impl | arch22 | arch35 |
| --- | --- | --- |
| `tilelang` | 不支持 | 支持 |
| `triton` | 支持 | 支持 |
| `auto` | 支持 | 支持 |
| `torch_native` | 支持 | 支持 |

## 签名

`auto` → 在 `arch35` 且已安装 `tilelang` 时选择 `tilelang`，否则选择 `triton`。

```python
from sgl_kernel_npu.operators.hyper_conn import hc_combine

def hc_combine(
    block,
    residual,
    normed,
    weight,
    hc,
    hs,
    *,
    norm_weight=None,
    norm_eps=1e-6,
    impl="auto",
):
    ...
```

## 说明

将同一行 block 加到四组 residual 中，每组使用自己的门控。固定 `hc=4`、`hs=2560`：

```text
gate = 2 * sigmoid(normed @ weight.T / 4)  # [R,4]
output[r, h*2560+d] = residual[r, h*2560+d] + gate[r, h] * block[r, d]
```

其中 `h=0..3`，`d=0..2559`。输出为连续 BF16 `[R,10240]`。当提供可选参数 `norm_weight`（`BF16 [10240]`）时，算子会在保留 BF16 combine 结果的基础上直接融合下一层 4×2560 Grouped Gemma RMSNorm 并返回 `(output, output_normed)`。`auto` 在 `arch35` 且 TileLang 可用时选择 `tilelang`，否则选择 `triton`。

所有张量位于同一 NPU，输入不修改；零行返回空输出。

## 参数与返回值

| 参数 | 类型 | 形状 / 类型 | 默认值 | 约束 |
| --- | --- | --- | --- | --- |
| `block` | Tensor | [R,2560], BF16 | required | 连续 NPU 输入。 |
| `residual / normed` | Tensor | [R,10240], BF16 | required | block 同设备连续输入。 |
| `weight` | Tensor | [4,10240], BF16 | required | block 同设备连续权重。 |
| `hc / hs` | int | — | required | 4 / 2560。 |
| `norm_weight` | Tensor \| None | [10240], BF16 | None | 仅关键字可选参数：`block.device` 上的连续权重，用于融合下一层 Grouped Gemma RMSNorm。 |
| `norm_eps` | float | — | 1e-6 | 仅关键字参数：提供 `norm_weight` 时使用的有限正 epsilon。 |
| `impl` | str | — | "auto" | 仅关键字参数：auto、tilelang、triton、torch_native。 |

| 返回值 | 类型 | 形状 | 类型 | 设备 / 布局 |
| --- | --- | --- | --- | --- |
| `output` | Tensor \| tuple[Tensor, Tensor] | [R,10240]（或一对 [R,10240]） | BF16 | 输入设备；新分配的连续张量。提供 `norm_weight` 时返回 `(output, output_normed)`。 |

## triton

默认实现。启动前检查输入元数据，支持 graph capture，以及原地更新输入后的 replay。

## torch_native

独立 CPU FP64 参考实现，结果返回输入设备。仅在图外使用，通过 `impl="torch_native"` 显式选择。

## 示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.hyper_conn import hc_combine

residual = torch.randn(1, 10240, device="npu", dtype=torch.bfloat16)
block = torch.randn(1, 2560, device="npu", dtype=residual.dtype)
weight = torch.zeros(4, 10240, device="npu", dtype=residual.dtype)
y = hc_combine(block, residual, residual, weight, 4, 2560, impl="auto")
```
