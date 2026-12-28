# qsa_sparse_attention

## 硬件支持

| impl | arch22 | arch35 |
| --- | --- | --- |
| `tilelang` | 不支持 | 支持 |
| `triton` | 支持 | 支持 |
| `auto` | 支持 | 支持 |
| `torch_native` | 支持 | 支持 |

## 签名

`auto` → 在 `arch35` 且已安装 `tilelang`、并满足硬件对齐与 GQA 约束（`64 <= D <= 256`、`D % 64 == 0`、`Hq // Hkv <= 16` 或可被 `2..16` 整除）时选择 `tilelang`，否则选择 `triton`。

```python
from sgl_kernel_npu.operators.attention import qsa_sparse_attention

def qsa_sparse_attention(q, k, v, slots, softmax_scale=None, *, impl="auto"):
    ...
```

## 说明

按物理槽位 `slots[R, S]` 计算通用稀疏 GQA。支持 BF16 `Q[R, Hq, D]`、`K/V[N, Hkv, D]`，适用于任意 `Hq % Hkv == 0`、`1 <= D <= 512` 以及任意槽位宽度 `S >= 0`。输出与 `Q` 同形状且连续；全 `-1` 行或 `S == 0` 输出零。`softmax_scale=None` 或 `0` 使用默认 `D**-0.5`。

所有张量位于同一 NPU，输入不修改；零行返回空输出。

对每个 query 头选择对应 GQA 键值头和 `slots` 指定的键值，再计算 `softmax(scale * QK.T) @ V`。独立 oracle 在 CPU FP64 中计算选中键值的 attention，直接舍入到 BF16。

## 参数与返回值

| 参数 | 类型 | 形状 / 类型 | 默认值 | 约束 |
| --- | --- | --- | --- | --- |
| `q` | Tensor | [R, Hq, D], BF16 | required | NPU；`Hq % Hkv == 0`、`1 <= D <= 512`；最后一维连续，允许行和头之间有间距。 |
| `k / v` | Tensor | [N, Hkv, D], BF16 | required | `q` 同设备连续缓存；允许存储偏移。 |
| `slots` | Tensor | [R, S], int32 | required | 同设备、列连续、`S >= 0`；负数为 padding，非负值必须小于 `N`。 |
| `softmax_scale` | float or None | — | None | `None` 和数值零均使用 `D**-0.5`。 |
| `impl` | str | — | "auto" | 仅关键字参数：`auto`、`tilelang`、`triton`、`torch_native`。 |

| 返回值 | 类型 | 形状 | 类型 | 设备 / 布局 |
| --- | --- | --- | --- | --- |
| `output` | Tensor | `q.shape` | BF16 | 输入设备；新分配的连续张量。 |

## tilelang

在 `arch35` 且安装 TileLang-Ascend（CANN 9.2+）时可用。通过预扫描 SimdVF 与双级流水 Cube+Vector MixedKernel 加速，要求头维度 `D` 为 64 的倍数且 `64 <= D <= 256`、GQA 分组可分解为 `<= 16` 的子组且 `q`/`k`/`v`/`slots` 元素数 `<= 2^31 - 1`。显式指定 `impl="tilelang"` 时对不支持的形状直接抛出 `ValueError` 而非回退。

## triton

启动前检查输入元数据，支持 graph capture 及原地更新输入后的 replay。在 `arch35` 上对 `6 <= Hq // Hkv <= 16` 且 `D ∈ {64, 128, 256, 512}` 走双循环 Cube GQA 路径；其他形状与 `arch22` 走向量稀疏路径。

## torch_native

独立 CPU FP64 参考实现，结果返回输入设备。仅在图外使用，通过 `impl="torch_native"` 显式选择。

## 示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.attention import qsa_sparse_attention

q = torch.randn(1, 16, 256, device="npu", dtype=torch.bfloat16)
k = torch.randn(16, 2, 256, device="npu", dtype=q.dtype)
v = torch.randn_like(k)
slots = torch.full((1, 2051), -1, device="npu", dtype=torch.int32)
slots[:, :16] = torch.arange(16, device="npu", dtype=torch.int32)
y = qsa_sparse_attention(q, k, v, slots, impl="auto")
```
