# fused_q_norm_rope

## 芯片支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `triton` | 支持 | 支持 |
| `torch_native` | 支持 | 支持 |

## 函数原型

`auto` 与 `triton` 注册到同一个入口函数。所有 Tensor 必须位于同一设备；`triton` 后端要求 NPU Tensor，`torch_native` 同时支持 CPU Tensor。

```python
from sgl_kernel_npu.operators.rope import fused_q_norm_rope

def fused_q_norm_rope(
    q_input,
    q_output,
    eps,
    freqs_cis,
    positions,
    *,
    impl="auto",
): ...
```

## 功能说明

将无权重逐头 RMSNorm 与尾部 `rope_dim` 通道的交错式部分 RoPE 融合为一次调用，语义与 ERNIE 5.5 Flash HCA / DSpark 注意力 q 路径使用的 CUDA `fused_q_norm_rope` kernel 一致。设 Batch 为 `B`、头数为 `H`、Head 维度为 `D`、旋转维度为 `R`、`N = D - R`，位置为 `p = positions[b]`：

```text
x      = q_input[b, h].float()                        # [D]
factor = rsqrt(mean(x * x) + eps)                     # FP32；eps 为 None 时跳过
x      = round_to_input_dtype(x * factor).float()     # eps 为 None 时跳过
y[:N]  = x[:N]                                        # 不旋转；有 eps 时为归一化后的值
for j in range(R // 2):
    x0, x1 = x[N + 2j], x[N + 2j + 1]
    c, s   = freqs_real[p, 2j], freqs_real[p, 2j + 1]
    y[N + 2j]     = x0 * c - x1 * s
    y[N + 2j + 1] = x0 * s + x1 * c
q_output[b, h] = cast(y, q_input.dtype)
```

`eps` 位于平方根**内部**，均值按全部 `D` 个元素除以 `head_dim`。与 CUDA kernel 一致，归一化结果在 RoPE 前先舍入到 `q_input.dtype`（BF16/FP16）。`eps=None` 时完全跳过 RMSNorm，仅复制非旋转通道并旋转尾部。

`freqs_cis` 为 `complex64` 表 `[max_pos, R/2]`（实部为 cos、虚部为 sin），或连续的 FP32 交错表 `[max_pos, R]`（偶数下标 `2j` 为 cos，奇数下标 `2j+1` 为 sin，等价于 `torch.view_as_real(freqs_cis).flatten(-2)`）。`positions[b]` 选取表的第 `p` 行。不会在 Host 端读取 `positions` 的设备值，调用方需保证其落在 `[0, max_pos)` 内。旋转采用相邻元素配对（GPT-J 交错布局）。

`q_input` 可以是 Batch stride 大于 `H * D` 的跨步视图，例如合并 `[q_up | gate]` 的 `wq_b` 投影输出上的 `qg[:, :q_up].unflatten(1, (H, D))`。算子把完整结果写入预分配的连续 `q_output` 并返回，不修改 `q_input`、`freqs_cis` 和 `positions`。

提前返回：参数校验完成后，若 `B == 0` 或 `H == 0`，算子不启动 Kernel，直接原样返回 `q_output`。

## 参数与返回值

参数在实现分发前仅在 Host 端基于元信息校验；类型、形状、Stride、Dtype、数值或设备不合法时抛出 `TypeError` 或 `ValueError`。

| 参数 | 类型 | Shape | Dtype | 默认值 | 描述与约束 |
| --- | --- | --- | --- | --- | --- |
| `q_input` | `torch.Tensor` | `[B, H, D]` | `torch.bfloat16`、`torch.float16` | 必填 | 位于 NPU 设备的输入 Q（`torch_native` 也接受 CPU）；`B >= 0`、`H >= 0`、`2 <= D <= 2048`。最后一维 stride 必须为 1，Head stride 必须等于 `D`；Batch stride 任意（可大于 `H * D`）。不修改输入。 |
| `q_output` | `torch.Tensor` | `[B, H, D]` | 与 `q_input` 相同 | 必填 | 连续输出缓冲区，shape、dtype 与设备均与 `q_input` 一致。`B > 0` 且 `H > 0` 时原地完整覆写；`B == 0` 或 `H == 0` 时原样返回。 |
| `eps` | `float` 或 `None` | — | — | 必填 | 加到 `rsqrt` 内部的有限正实数，或 `None` 跳过 RMSNorm。`0`、负数、NaN、Inf、`bool` 及非数值类型会被拒绝（`ValueError`/`TypeError`）。 |
| `freqs_cis` | `torch.Tensor` | `[max_pos, R // 2]`（complex64）或 `[max_pos, R]`（FP32） | `torch.complex64` 或 `torch.float32` | 必填 | 与 `q_input` 同设备的连续 2D 表；`max_pos >= 1`。complex64 的实部/虚部分别为 cos/sin；float32 在偶数/奇数下标交错存储 cos/sin。`R` 须为偶数且满足 `2 <= R <= D`。不修改输入。 |
| `positions` | `torch.Tensor` | `[B]` | `torch.int32` 或 `torch.int64` | 必填 | 与 `q_input` 同设备的 1D Tensor，长度为 `B`，支持任意 stride。不在 Host 端读取其数值，须落在 `[0, max_pos)` 内。不修改输入。 |
| `impl` | `str` | — | — | `"auto"` | 仅限关键字参数；可选 `"auto"`、`"triton"` 或 `"torch_native"`。`auto` 选择 Triton 实现。 |

旋转宽度由 `freqs_cis` 推导：complex64 为 `R = 2 * shape[1]`，FP32 为 `R = shape[1]`。`D` 须满足 `2 <= D <= 2048`；`R` 须为偶数且满足 `2 <= R <= D`。元信息不合法时抛出 `TypeError` 或 `ValueError`，不同步设备数据。`D` 的上限用于约束非旋转段与旋转尾部 Block，使活跃 FP32 向量保持在 Unified Buffer 预算范围内。

| 返回值 | 类型 | Shape | Dtype | 描述与约束 |
| --- | --- | --- | --- | --- |
| `q_output` | `torch.Tensor` | `[B, H, D]` | 与 `q_input` 相同 | 返回传入的同一 Tensor 对象，位于同一设备，内容为融合结果。`B == 0` 或 `H == 0` 时不启动 Kernel，原样返回。 |

副作用：`q_output` 被原地写入并返回；不修改 `q_input`、`freqs_cis` 与 `positions`。`q_output` 不得与 `q_input` 或 `freqs_cis` 存在内存别名。

## triton 后端

每个 Batch 行对应一个 program，并在内部循环所有 Head：`positions[b]` 与 `freqs_cis` 行只加载一次，在该 Batch 的各 Head 间复用。非旋转片段与旋转尾部各以连续带 Mask 的 Block 加载一次（不做 stride-2 收集/写回），其平方只累加一次得到 RMSNorm 系数，归一化结果舍入到输入 dtype，尾部在寄存器内通过 `reshape`/`split`/`join` 解交错后再做 FP32 旋转，最后写回时转换 dtype。`head_dim`、`rope_dim` 与 Head 数均为编译期常量，`q_input` 的 Batch stride 与 `positions` stride 在运行时传入，无需 Host 同步或输入拷贝。输入须位于 NPU。

## torch_native 后端

独立的 PyTorch 向量化参考实现，用于精度对比，不调用 Triton。同时支持两种 `freqs_cis` dtype，可在 CPU 或 NPU 上处理合法输入。

## 调用示例

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.rope import fused_q_norm_rope

T, H, D, R = 17, 8, 512, 64
q_up = H * D
gate_dim = 256
# q 是合并 [q_up | gate] 投影输出的跨步视图。
qg = torch.randn(T, q_up + gate_dim, dtype=torch.bfloat16, device="npu")
q = qg[:, :q_up].unflatten(1, (H, D))

angles = torch.randn(256, R // 2, dtype=torch.float32)
freqs_cis = torch.complex(angles.cos(), angles.sin()).to("npu")
positions = torch.randint(0, 256, (T,), dtype=torch.int64, device="npu")

q_out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
result = fused_q_norm_rope(q, q_out, 1e-6, freqs_cis, positions)
assert result is q_out
q_ref = torch.empty_like(q_out)
fused_q_norm_rope(q, q_ref, 1e-6, freqs_cis, positions, impl="torch_native")
torch.testing.assert_close(q_out, q_ref, rtol=1e-2, atol=1e-2)
```
