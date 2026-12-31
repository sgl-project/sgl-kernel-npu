# mHC Mega 边界融合

**自动求导：** 此算子仅用于推理。需要梯度的输入在后端调用前会被 detach，即使启用了梯度记录也不会通过这些输入传播梯度。

## 硬件支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `deep_gemm` | 不支持 | 支持（32 AI core） |
| `torch_native` | 支持 | 支持 |

在 arch35 上，当 DeepGEMM-Ascend 提供 `mega_mhc` 且当前设备有 32 个 AI core 时，`auto` 选择 `deep_gemm`。`mhc_mega_boundary_available(device)` 在不启动 kernel 的情况下检查相同条件。缺少依赖、少于 32 core 或不支持的架构会在分发前被拒绝。

## 接口

```python
from sgl_kernel_npu.operators.hyper_conn import (
    mhc_mega_boundary,
    mhc_mega_boundary_available,
)

def mhc_mega_boundary(
    x,
    residual,
    pre,
    post,
    comb,
    fn,
    scale,
    base,
    weight,
    rms_eps,
    hc_eps,
    norm_eps,
    sinkhorn_iters,
    *,
    impl='auto',
):
    ...

def mhc_mega_boundary_available(device) -> bool:
    ...
```

## 说明

一次启动内融合 DeepSeek V4.1 mHC 的后置更新、下一子层 pre 混流、RMSNorm 以及下一组混合统计量预测。合流使用前面子层携带的 `pre` 权重，而不是从更新后的残差新生成的 `next_pre`。

```text
updated[t, k, d] = post[t, k] * x[t, d] + sum_j comb[t, j, k] * residual[t, j, d]
mixed[t, d] = sum_k pre[t, k] * updated[t, k, d]
normalized[t, d] = RMSNorm(mixed[t, :], weight, norm_eps) * weight[d]
```

下一组 `(next_pre, next_post, next_comb)` 由 `updated` 和 `fn`、`scale`、`base`、`rms_eps`、`hc_eps`、`sinkhorn_iters` 计算。残差更新和合流以 FP32 累加，输出保持下表中说明的 dtype。

## 参数

| 参数 | 类型 | 默认值 | 约束 |
| --- | --- | --- | --- |
| x | Tensor | 必填 | 连续 BF16 NPU 张量，形状 `[T, C]`，`T >= 1`。 |
| residual | Tensor | 必填 | 同一 NPU 上连续的 BF16 张量，形状 `[T, n, C]`，`n >= 1`。 |
| pre | Tensor | 必填 | 连续 FP32 张量，形状 `[T, n]`；携带给下一次合流的权重。 |
| post | Tensor | 必填 | 连续 FP32 张量，形状 `[T, n]`。 |
| comb | Tensor | 必填 | 连续 FP32 张量，形状 `[T, n, n]`；`comb[j, k]` 将旧流 `j` 混入新流 `k`。 |
| fn | Tensor | 必填 | 连续 FP32 投影矩阵，形状 `[n * (n + 2), n * C]`。 |
| scale | Tensor | 必填 | 连续 FP32 张量，形状 `[3]`。 |
| base | Tensor | 必填 | 连续 FP32 张量，形状 `[n * (n + 2)]`。 |
| weight | Tensor | 必填 | 连续 BF16 RMSNorm 权重，形状 `[C]`。 |
| rms_eps | float | 必填 | 下一组混合投影的正 RMS epsilon。 |
| hc_eps | float | 必填 | gate 和 Sinkhorn 的正稳定性 epsilon。 |
| norm_eps | float | 必填 | 下一子层输入的 RMSNorm 正 epsilon。 |
| sinkhorn_iters | int | 必填 | 正整数，Sinkhorn 迭代次数。 |
| impl | str | 'auto' | 仅限关键字：`"auto"`、`"deep_gemm"` 或 `"torch_native"`。 |

## 返回值

| 名称 | 类型 | 约束 |
| --- | --- | --- |
| updated | Tensor | `[T, n, C]` BF16，后置更新后的残差。 |
| normalized | Tensor | `[T, C]` BF16，归一化后的下一子层输入。 |
| next_pre | Tensor | `[T, n]` FP32，由 `updated` 预测的 pre 权重。 |
| next_post | Tensor | `[T, n]` FP32，由 `updated` 预测的 post gate。 |
| next_comb | Tensor | `[T, n, n]` FP32，由 `updated` 预测的混合矩阵。 |

最后三个张量以元组 `(next_pre, next_post, next_comb)` 返回。

## deep_gemm

调用 DeepGEMM-Ascend 的 `deep_gemm.mega_mhc`。Ascend 后端要求 arch35 和 32 个 AI core。本算子不暴露可选的 `y_fp8` / `y_gemm_sf` handoff 输出。执行错误不会重试 `torch_native`。

## torch_native

独立 eager PyTorch 参考，由 `mhc_post_dpskv4` 和 `mhc_pre_dpskv4` 的 `torch_native` 参考组合，再执行 FP32 RMSNorm。仅用于正确性检查，不自动替代生产实现，也不保证图捕获。

## 示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.hyper_conn import mhc_mega_boundary

t, n, c = 4, 4, 5120
x = torch.randn(t, c, device="npu", dtype=torch.bfloat16)
residual = torch.randn(t, n, c, device="npu", dtype=torch.bfloat16)
pre = torch.sigmoid(torch.randn(t, n, device="npu", dtype=torch.float32))
post = 2 * torch.sigmoid(torch.randn(t, n, device="npu", dtype=torch.float32))
comb = torch.randn(t, n, n, device="npu", dtype=torch.float32).softmax(-1)
fn = torch.randn(n * (n + 2), n * c, device="npu", dtype=torch.float32) * 0.01
scale = torch.tensor([0.1, 0.2, 0.3], device="npu", dtype=torch.float32)
base = torch.zeros(n * (n + 2), device="npu", dtype=torch.float32)
weight = torch.ones(c, device="npu", dtype=torch.bfloat16)
updated, normalized, (next_pre, next_post, next_comb) = mhc_mega_boundary(
    x, residual, pre, post, comb, fn, scale, base, weight, 1e-6, 1e-6, 1e-6, 20
)
```

先构建安装当前 wheel 并初始化 SDK。上例只演示接口，不能替代 NPU 精度、性能或端到端验证。

```bash
python3 -m pytest tests/python/operators/hyper_conn/test_mhc_mega_boundary.py \
  --impl auto --impl-ref torch_native --skip-acc-check=false --enable-perf=false -v -s -rs
```
