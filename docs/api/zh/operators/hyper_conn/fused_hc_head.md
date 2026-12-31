# fused_hc_head

## 芯片支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `triton` / `auto` | 支持 | 支持 |
| `torch_native` | 支持 | 支持 |

`auto` 选择 `triton`。所有 Tensor 参数必须位于同一 NPU 设备。

## 函数原型

```python
from sgl_kernel_npu.operators.hyper_conn import fused_hc_head

def fused_hc_head(
    x,
    hc_fn,
    hc_scale,
    hc_base,
    norm_eps,
    hc_eps,
    eps_outside_sqrt=False,
    *,
    impl="auto",
): ...
```

## 功能说明

将 HC Head 的 RMS 统计、线性投影、Sigmoid Gate 与 `M` 路 Residual Stream 加权归约融合为一次调用。设 `T` 为 Token 数、`M` 为 Stream 数、`D` 为 Hidden Size、`K = M * D`：

```text
flat     = x.reshape(T, K).float()
mean_sq  = sum(flat * flat, dim=-1) / K
inv_rms  = 1 / (sqrt(mean_sq) + norm_eps)      # eps_outside_sqrt=True
inv_rms  = rsqrt(mean_sq + norm_eps)           # eps_outside_sqrt=False
mix      = flat @ hc_fn.T * inv_rms
gate     = sigmoid(mix * hc_scale + hc_base) + hc_eps
y        = sum_m gate[t, m] * x[t, m, d]
```

参与最终加权求和的是**原始 x**，不是归一化后的值。中间投影、RMS 统计、Gate 和归约均使用 FP32，最后转换回 `x.dtype`。`eps_outside_sqrt` 区分 ERNIE 5.5 Flash（`True`）与 DeepSeek V4（`False`）的 EPS 语义。

## 参数与返回值

下表描述公开调用约定与校验要求。

| 参数 | 类型 | Shape | Dtype | 默认值 | 描述与约束 |
| --- | --- | --- | --- | --- | --- |
| `x` | `torch.Tensor` | `[T, M, D]` | `torch.bfloat16`、`torch.float16` | 必填 | NPU 上的连续残差流，要求 `1 <= M <= 64`、`D >= 1`。 |
| `hc_fn` | `torch.Tensor` | `[M, M * D]` | `torch.float32` | 必填 | 连续投影矩阵，已按 SGLang 加载方向转置；与 `x` 位于同一设备。 |
| `hc_scale` | `torch.Tensor` | `[1]` | `torch.float32` | 必填 | 连续共享 Gate 标量，与 `x` 位于同一设备；0 维或 `[1, 1, 1]` 等其他形状均会被拒绝。 |
| `hc_base` | `torch.Tensor` | `[M]` | `torch.float32` | 必填 | 连续每路 Stream 的 Bias，与 `x` 位于同一设备。 |
| `norm_eps` | `float` | — | — | 必填 | 有限正数，RMS Epsilon。 |
| `hc_eps` | `float` | — | — | 必填 | 有限非负数，Sigmoid 之后相加。 |
| `eps_outside_sqrt` | `bool` | — | — | `False` | `True` 时 `norm_eps` 位于根号外。 |
| `impl` | `str` | — | — | `"auto"` | 仅限关键字参数；可选 `"auto"`、`"triton"`、`"torch_native"`。`auto` 选择 `triton`。 |

| 返回值 | 类型 | Shape | Dtype | 描述与约束 |
| --- | --- | --- | --- | --- |
| `y` | `torch.Tensor` | `[T, D]` | `x.dtype` | 新分配的连续张量，与 `x` 位于同一 NPU 设备。 |

输入不被修改；`T=0` 返回 `[0, D]` 空张量。校验会在任何后端执行前以 `TypeError` 拒绝非 Tensor 参数及非法标量类型（如非实数/布尔类型的 epsilon 或非布尔类型的 `eps_outside_sqrt`），并以 `ValueError` 拒绝非法形状、dtype、非 NPU 或不一致设备、非连续张量以及非有限/越界的 epsilon 值。

## triton 后端

每个 Token 一个 program，两次遍历：Pass 1 按 `BLOCK_K` 分块累加平方和与 `M` 路投影，Pass 2 按 `BLOCK_D` 重读原始 Stream 做 FP32 加权归约。Tile 大小根据 `M` 的 2 的幂分块派生，使存活的 `M x BLOCK_K`（Pass 1）与 `M x BLOCK_D`（Pass 2）FP32 分块均不超过 16384 个元素的预算；`M=4` 时选用 4096/1024 组合，更大的 `M` 会缩小 Tile。校验将 `M` 限制为不超过 64，以使每路 Gate 向量和 Tile 保持有界。`hc_fn` 行的 64 位基址与 Pass 2 的残差 Stream 基址均在 Tile 循环外计算，`hc_fn` 不整块加载到 UB。`norm_eps` 与 `hc_eps` 为运行时 Kernel 参数（`do_not_specialize`），修改 epsilon 不会触发重新编译；`eps_outside_sqrt`、`M`、`D` 参与 Kernel 特化。关闭 FP 融合以保持 FP32 中间语义，支持 Graph Capture/Replay。

## torch_native 后端

独立、完全 Tensor 化的 PyTorch 实现，不调用 Triton Kernel。

## 调用示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.hyper_conn import fused_hc_head

T, M, D = 8, 4, 4096
x = torch.randn(T, M, D, dtype=torch.bfloat16, device="npu")
hc_fn = torch.randn(M, M * D, dtype=torch.float32, device="npu") / (M * D) ** 0.5
hc_scale = torch.ones(1, dtype=torch.float32, device="npu")
hc_base = torch.zeros(M, dtype=torch.float32, device="npu")
y = fused_hc_head(
    x, hc_fn, hc_scale, hc_base,
    norm_eps=1e-6, hc_eps=1e-6, eps_outside_sqrt=True,
    impl="auto",  # 默认 auto，使用 Triton
)
```
