# hc_mix

## 硬件支持

| impl | arch22 | arch35 |
| --- | --- | --- |
| `tilelang` | 不支持 | 支持 |
| `triton` | 支持 | 支持 |
| `auto` | 支持 | 支持 |
| `torch_native` | 支持 | 支持 |

## 签名

`auto` → 在 `arch35` 且已安装 `tilelang`、并且 `hs` 为 `[64, 8192]` 范围内的 64 倍数时选择 `tilelang`，否则选择 `triton`。

```python
from sgl_kernel_npu.operators.hyper_conn import hc_mix

def hc_mix(x, down, up, hc, hs, *, impl="auto"):
    ...
```

## 说明

通用 Hyper-Connection 门控混合，支持任意正整数 `(hc, hs, L)`。输入为连续 BF16 `x[R, hc*hs]`、`down[L, hc*hs]`、`up[hc*hs, L]`，输出连续 BF16 `[R, hs]`。

所有张量位于同一 NPU，输入不修改；零行返回空输出。

令 `h = SiLU(x @ down.T / hc)`、`g = sigmoid(h @ up.T)`，将 `x` 和 `g` 变为 `[R, hc, hs]`，输出 `sum(g * x, dim=1) / hc`。两个加速后端均以 BF16 执行投影 GEMM 与 SiLU 激活存储，在 FP32 中执行累加、SiLU 与加权求和，最终结果舍入到 BF16。

## 参数与返回值

| 参数 | 类型 | 形状 / 类型 | 默认值 | 约束 |
| --- | --- | --- | --- | --- |
| `x` | Tensor | [R, hc*hs], BF16 | required | 连续 NPU 输入。 |
| `down` | Tensor | [L, hc*hs], BF16 | required | `x` 同设备连续权重，`L >= 1`。 |
| `up` | Tensor | [hc*hs, L], BF16 | required | `x` 同设备连续权重。 |
| `hc / hs` | int | — | required | 正整数（`hc >= 1`、`hs >= 1`）。 |
| `impl` | str | — | "auto" | 仅关键字参数：`auto`、`tilelang`、`triton`、`torch_native`。 |

| 返回值 | 类型 | 形状 | 类型 | 设备 / 布局 |
| --- | --- | --- | --- | --- |
| `output` | Tensor | [R, hs] | BF16 | 输入设备；新分配的连续张量。 |

## tilelang

在 `arch35` 且安装 TileLang-Ascend（CANN 9.2+）时可用，要求 `hs` 为 `[64, 8192]` 内的 64 倍数。小 batch（`R <= 32`）且 `L <= 512` 为 16 倍数时走融合 Cube MixedKernel，其余走 `F.linear` 搭配 TileLang SimdVF 核。显式指定 `impl="tilelang"` 时对不支持的形状抛出 `ValueError`。

## triton

启动前检查输入元数据，支持任意正整数 `(hc, hs, L)`、graph capture 以及原地更新输入后的 replay。

## torch_native

独立 CPU FP64 参考实现，结果返回输入设备。仅在图外使用，通过 `impl="torch_native"` 显式选择。

## 示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.hyper_conn import hc_mix

x = torch.randn(1, 8192, device="npu", dtype=torch.bfloat16)
down = torch.zeros(256, 8192, device="npu", dtype=x.dtype)
up = torch.zeros(8192, 256, device="npu", dtype=x.dtype)
y = hc_mix(x, down, up, 4, 2048, impl="auto")
```
