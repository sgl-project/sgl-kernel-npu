# hc_mix

## 硬件支持

由于 arch22 系列成员验证方式不同，此处分开列出。A3 指 Ascend910_93 系列，A2 指 Ascend910B 系列。

| 实现 | arch22 A3 | arch22 A2 | arch35 |
| --- | --- | --- | --- |
| `tilelang` | 不支持 | 不支持 | 支持 |
| `triton` | 支持 | 未验证 | 支持 |
| `triton_cube` | 仅支持 Ascend910_9362 | 不支持 | 不支持 |
| `ascendc` | 支持 | 未验证 | 不支持 |
| `auto` | 支持 | 未验证 | 支持 |
| `torch_native` | 支持 | 未验证 | 支持 |

`auto` 在 `arch35` 且已安装 `tilelang`、`return_extra_rows == 0` 并且 `hs` 为 `[64, 8192]` 范围内的 64 倍数时优先选择 `tilelang`，其余情况在 `arch22` 和 `arch35` 上均选择通用 `triton` 路径。
显式指定 `impl="ascendc"` 时调用 arch22 CANN/ACLNN AIV 算子 `hyper_conn_scaled_silu` 与 `hyper_conn_branch_mix`（`SUPPORTED_ARCHS 2201`）配合 BF16 `F.linear` 投影；在 arch35 上由注册表直接抛出 `UnsupportedGenerationError`。

## 接口

```python
from sgl_kernel_npu.operators.hyper_conn import hc_mix

def hc_mix(x, down, up, hc, hs, *, return_extra_rows=0, impl="auto"):
    ...
```

## 功能说明

对 `[rows, hc * hs]` 归一化残差执行低秩门控与多分支加权平均，支持任意正整数 `(hc, hs, low_rank)`：

```text
t   = (x @ down[:low_rank].T) / hc
h   = t * sigmoid(t)
g   = sigmoid(h @ up.T)
out = sum_c (g[:, c, :] * x[:, c, :]) / hc
```

所有张量位于同一 NPU，输入不修改；零行返回空输出。当 `return_extra_rows > 0` 时，`down` 包含尾部融合权重行，算子返回 `(out, extra)`。

## 参数与返回值

| 参数 | 类型 | 形状 / 数据类型 | 默认值 | 说明 |
| --- | --- | --- | --- | --- |
| `x` | `torch.Tensor` | `[R, hc * hs]`，BF16 | 必填 | NPU 连续输入。 |
| `down` | `torch.Tensor` | `[low_rank, hc * hs]`（或 `[>= low_rank + return_extra_rows, hc * hs]`），BF16 | 必填 | 同设备连续权重；`ascendc` 要求 `low_rank` 为 `[16, 4096]` 内 16 的倍数。 |
| `up` | `torch.Tensor` | `[hc * hs, low_rank]`，BF16 | 必填 | 同设备连续权重；`ascendc` 另支持预转换 `FRACTAL_NZ`。 |
| `hc` | `int` | — | 必填 | 正整数（`ascendc` 要求 `[1, 8]` 内 2 的幂）。 |
| `hs` | `int` | — | 必填 | 正整数（`ascendc` 要求 `[16, 4096]` 内 16 的倍数）。 |
| `return_extra_rows` | `int` | — | `0` | 可选仅关键字非负整数（仅 `triton` / `torch_native` 支持）。 |
| `impl` | `str` | — | `"auto"` | 仅关键字：`auto`、`tilelang`、`triton`、`triton_cube`、`ascendc`、`torch_native`。 |

| 返回值 | 类型 | 形状 | 数据类型 | 说明 |
| --- | --- | --- | --- | --- |
| `output` | `torch.Tensor` \| `tuple[torch.Tensor, torch.Tensor]` | `[R, hs]`（或 `([R, hs], [R, return_extra_rows])`） | `torch.bfloat16` | 新分配的同设备连续输出。 |

## tilelang 后端

在 `arch35` 且安装 TileLang-Ascend（CANN 9.2+）时可用，要求 `return_extra_rows == 0` 且 `hs` 为 `[64, 8192]` 内的 64 倍数。小 batch（`R <= 32`）且 `low_rank <= 512` 为 16 倍数时走融合 Cube MixedKernel（直接对 FP32 GEMM 累加器执行缩放 SiLU 与 sigmoid 后再舍入为 BF16），其余走 BF16 `F.linear` 搭配 TileLang SimdVF 核（阶段间舍入为 BF16）。显式指定 `impl="tilelang"` 时对不支持的形状抛出 `ValueError`。

## triton 后端

使用 BF16 `F.linear` 执行上下投影，并在融合 Triton 核中以 FP32 计算缩放 SiLU 与多分支加权平均。各阶段边界处 `proj = F.linear(x, down)`、缩放 SiLU 输出 `activated` 与 `gates = F.linear(activated, up)` 均会舍入为 BF16，仅缩放 SiLU 内部计算和最终加权求和保持 FP32 并在输出时舍入为 BF16。启动前检查输入元数据，支持任意正整数 `(hc, hs, low_rank)`、可选 `return_extra_rows`、graph capture 以及原地更新输入后的 replay。

## triton_cube 后端

可选实现 `triton_cube` 仅替换第一次投影，要求连续 BF16 ND 输入，行数为 8、16、32 或 64，
`hc=4`、`hs=2048`、低秩维度 256，且无额外行。每个输出块使用 FP32 累加并写回 BF16。
图回放时读取当前权重。`auto` 的选择逻辑不变。

## ascendc 后端

`F.linear` 投影以 BF16 执行（`up` 支持 ND 或预转换的 `FRACTAL_NZ`），各 AIV 向量阶段内部以 FP32 计算并在阶段输出边界舍入为 BF16。支持 `[1, 8]` 内 2 的幂次 `hc` 以及 `[16, 4096]` 内 16 倍数的 `hs` 与 `low_rank`。

## torch_native 后端

独立 CPU FP64 精度参考实现。

## 示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.hyper_conn import can_use_hc_mix_cube, hc_mix

x = torch.randn(32, 8192, device="npu", dtype=torch.bfloat16)
down = torch.zeros(256, 8192, device="npu", dtype=torch.bfloat16)
up = torch.zeros(8192, 256, device="npu", dtype=torch.bfloat16)
y_auto = hc_mix(x, down, up, 4, 2048)
if can_use_hc_mix_cube(x, down, up, 4, 2048):
    y_cube = hc_mix(x, down, up, 4, 2048, impl="triton_cube")
y_ascendc = hc_mix(x, down, up, 4, 2048, impl="ascendc")
```
