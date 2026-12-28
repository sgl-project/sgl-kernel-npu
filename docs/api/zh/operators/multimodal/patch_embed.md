# patch_embed

## 硬件支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `torch_native` | 未验证 | 已验证 |

## 函数签名

```python
from sgl_kernel_npu.operators.multimodal import patch_embed

def patch_embed(x, weight, bias=None, *, impl="auto"):
    ...
```

`auto` 选择 `torch_native`。

## 功能说明

用卷积核与步长相等、无 padding 的卷积 stem 对不重叠的图像 patch 做嵌入。patch 矩阵由一次布局拷贝得到，再用一次矩阵乘完成投影；结果直接以通道在后（channel-last）的顺序返回，不需要额外的转置。适用于框架卷积在本设备上会选到慢路径的视觉塔 stem。

## 参数

| 参数 | 类型 | 说明与约束 |
| --- | --- | --- |
| `x` | Tensor `[N,C,H,W]` | NPU 图像张量；FP32、FP16、BF16。`H`、`W` 必须能被 `K` 整除；非连续输入会先拷贝。 |
| `weight` | Tensor `[O,C,K,K]` | 方形卷积核 `K` 的 stem 权重；`C` 必须与 `x` 一致。 |
| `bias` | Tensor `[O]` 或 None | 可选的逐通道偏置，会转成输入 dtype。 |
| `impl` | str | 默认 `auto`，也可指定 `torch_native`。 |

## 返回值

| 返回值 | 类型 | 说明 |
| --- | --- | --- |
| `patch_embed` | Tensor `[N,H//K,W//K,O]` | dtype、device 与输入一致，连续存储；patch 行按（通道、核行、核列）排序。 |

## torch_native

将图像视为 `[N, C, H//K, K, W//K, K]`，转置为 `[N, H//K, W//K, C, K, K]`，展平成 patch 矩阵后与展平的权重相乘，偏置通过 `addmm` 融合。

## 示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.multimodal import patch_embed

x = torch.randn((1, 3, 64, 64), device="npu", dtype=torch.bfloat16)
weight = torch.randn((768, 3, 16, 16), device="npu", dtype=torch.bfloat16)
out = patch_embed(x, weight, impl="torch_native")
assert out.shape == (1, 4, 4, 768)
```
