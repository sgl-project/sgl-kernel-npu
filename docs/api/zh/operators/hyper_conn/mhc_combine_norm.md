# mhc_combine_norm

## 硬件支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `triton` | 支持 | 未验证 |
| `torch_native` | 支持 | 未验证 |

## 函数签名

```python
from sgl_kernel_npu.operators.hyper_conn import mhc_combine_norm

mhc_combine_norm(residual, pre, norm_weight, eps, *, layer_output=None, post=None, comb=None, impl="auto")
```

## 功能说明

使用**调用方传入的** `pre` 系数合并四路残差并执行一次 RMSNorm。可先更新各目标路：`updated[i] = post[i] * layer_output + sum(comb[j, i] * residual[j] for j in range(4))`。残差更新和加权合并各自舍入到 BF16，再以 FP32 归一化。调用方仍需计算下一组系数并管理流间依赖，不能用此算子直接替换 `mhc_pre_dpskv4`。

## 参数及返回值

所有张量须在同一张 NPU 上且连续。最后三个张量应同时提供或同时省略。

| 参数 | 类型与形状 | 含义 |
| --- | --- | --- |
| `residual` | BF16 `[tokens, 4, 5120]` | 四路输入残差。 |
| `pre` | FP32 `[tokens, 4]` | 本次合并系数。 |
| `norm_weight` | BF16 `[5120]` | RMSNorm 权重。 |
| `eps` | float | RMSNorm 的有限正数稳定项。 |
| `layer_output` | BF16 `[tokens, 5120]` | 可选的层输出。 |
| `post` | FP32 `[tokens, 4]` | 可选的层输出权重。 |
| `comb` | FP32 `[tokens, 4, 4]` | 可选混合矩阵，后两维依次为源路、目标路。 |
| `impl` | str | `auto` 选择 `triton`，`torch_native` 选择参考实现。 |

返回 BF16 的 `(updated, normalized)`，形状分别为 `[tokens, 4, 5120]` 和 `[tokens, 5120]`。不修改输入。不更新残差时，`updated` 与 `residual` 共享存储。

## triton 后端

每个程序依次处理分配到的 token 行，按 4096 和 1024 两块计算平方和，合并结果无需写回全局内存。

## torch_native 后端

依次计算可选的残差更新、加权合并和 RMSNorm。归约顺序不同可能产生少量舍入差异。

## 示例

```python
import torch
from sgl_kernel_npu.operators.hyper_conn import mhc_combine_norm

residual = torch.randn(8, 4, 5120, device="npu", dtype=torch.bfloat16)
pre = torch.full((8, 4), 0.25, device=residual.device, dtype=torch.float32)
gain = residual.new_ones(5120)
updated, normalized = mhc_combine_norm(residual, pre, gain, 1e-6)
assert normalized.shape == (8, 5120)
```
