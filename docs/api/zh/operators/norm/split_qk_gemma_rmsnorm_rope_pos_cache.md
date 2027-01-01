# split_qk_gemma_rmsnorm_rope_pos_cache

## 芯片支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `triton` | 不支持 | 支持 |
| `torch_native` | 不支持 | 未验证 |

## 函数原型

```python
from sgl_kernel_npu.operators.norm import split_qk_gemma_rmsnorm_rope_pos_cache

def split_qk_gemma_rmsnorm_rope_pos_cache(
    input_tensor,
    positions,
    cos_sin_cache,
    q_weight,
    k_weight,
    eps,
    *,
    impl="auto",
):
    ...
```

`auto` 选择延迟导入的 `triton` 实现。算子只注册到 arch35，不会静默回退到其他后端。

## 功能说明

该算子面向 TP8 下的 MiniMax M3.1 MSA index projection：拆分打包的 Q/K，
分别执行 per-head Gemma RMSNorm，再从 positions 指定的缓存行读取频率，执行
64 维 NeoX RoPE。一次 CANN RMSNorm 同时生成 Q 和两组 reciprocal RMS；
Triton kernel 复用 K 的 reciprocal RMS，乘独立的 K 权重，旋转两个 head 并写回。

输入每行由一个 128 维 Q 和一个 128 维 K 顺序拼接。`q_weight` 和
`k_weight` 是直接使用的 Gemma multiplier（例如 SGLang 的 `gemma_weight`），
算子不会再加 1。缓存按 `[cos32 | sin32]` 排列。positions 在设备上转为
int32 并截断到 `[0, max_seq - 1]`，不会破坏图捕获。

对于每个 head $x \in \{q,k\}$ 及其直接乘数 $w_x$，归一化为

$$
n_x=\operatorname{BF16}\left(x\,\operatorname{rsqrt}
\left(\operatorname{mean}(x^2)+\epsilon\right)w_x\right).
$$

将前 64 维写成两个 32 维部分 $(a,b)$，旋转结果为

$$
\operatorname{RoPE}(n_x)_{0:64}=\operatorname{BF16}
\left(a\cos-b\sin,\ b\cos+a\sin\right),
$$

第 64 至 127 维保留归一化后的 BF16 值。

## 参数与返回值

| 参数 | 类型 | Shape | Dtype | 默认值 | 描述与约束 |
| --- | --- | --- | --- | --- | --- |
| `input_tensor` | Tensor | `[N, 256]` | BF16 | 必填 | NPU 上连续打包的 Q/K；N 必须为正偶数。 |
| `positions` | Tensor | `[N]` | int32/int64 | 必填 | 同一 NPU 上的连续缓存行索引。 |
| `cos_sin_cache` | Tensor | `[max_seq, 64]` | BF16 | 必填 | 同一 NPU 上非空、连续的 packed cos/sin 缓存。 |
| `q_weight` | Tensor | `[128]` | BF16 | 必填 | 同一 NPU 上连续的 Q Gemma 直接乘数。 |
| `k_weight` | Tensor | `[128]` | BF16 | 必填 | 同一 NPU 上连续的 K Gemma 直接乘数。 |
| `eps` | int/float | 标量 | — | 必填 | 有限正 Python RMSNorm epsilon；不接受 bool。 |
| `impl` | str | — | — | `"auto"` | 仅限关键字：`auto`、`triton` 或 `torch_native`。 |

返回 `(q, k)`。两个输出都是输入设备上的新建连续 BF16 tensor，shape 均为
`[N, 128]`。算子不修改输入。

| 返回值 | 类型 | Shape | Dtype | 描述 |
| --- | --- | --- | --- | --- |
| `q` | Tensor | `[N, 128]` | BF16 | 输入 NPU 上新建的连续归一化并旋转后的 Q。 |
| `k` | Tensor | `[N, 128]` | BF16 | 输入 NPU 上新建的连续归一化并旋转后的 K。 |

## triton 后端

Triton 后端保留生产路径中 CANN RMSNorm 的归约和 BF16 舍入边界。每个
Triton tile 处理两行，这是 M3.1 target-verify 图 shape 8、64、256、512
上已验证的布局。

## torch_native 后端

独立的 `torch_native` 后端用 FP32 计算 RMSNorm，在 RoPE 前显式舍入到
BF16，再用 FP32 旋转并输出 BF16。由于归约顺序和 reciprocal square root
可能不同，不要求逐位一致；精度测试使用仓库的 BF16 容差。

## 调用示例

```python
import torch

from sgl_kernel_npu.operators.norm import split_qk_gemma_rmsnorm_rope_pos_cache

rows = 8
packed_qk = torch.randn(rows, 256, device="npu", dtype=torch.bfloat16)
positions = torch.arange(rows, device="npu", dtype=torch.int64)
angles = torch.zeros(128, 32, device="npu", dtype=torch.bfloat16)
cos_sin_cache = torch.cat((angles.cos(), angles.sin()), dim=-1)
q_weight = torch.ones(128, device="npu", dtype=torch.bfloat16)
k_weight = torch.ones_like(q_weight)
q, k = split_qk_gemma_rmsnorm_rope_pos_cache(
    packed_qk,
    positions,
    cos_sin_cache,
    q_weight,
    k_weight,
    1e-6,
)
q_ref, k_ref = split_qk_gemma_rmsnorm_rope_pos_cache(
    packed_qk,
    positions,
    cos_sin_cache,
    q_weight,
    k_weight,
    1e-6,
    impl="torch_native",
)
```
