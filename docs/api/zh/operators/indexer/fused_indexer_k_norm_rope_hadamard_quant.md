# fused_indexer_k_norm_rope_hadamard_quant

## 芯片支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `triton` | 支持 | 未验证 |
| `torch_native` | 支持 | 未验证 |

## 函数原型

默认 `impl="auto"` 与 `"triton"` 绑定至同一入口；省略 `impl` 或传入 `"auto"` 均选择 Triton 实现，不执行运行时后端静默回退。

```python
from sgl_kernel_npu.operators.indexer import fused_indexer_k_norm_rope_hadamard_quant

def fused_indexer_k_norm_rope_hadamard_quant(
    k_proj,
    norm_weight,
    norm_bias=None,
    eps=1e-6,
    positions=None,
    cos_sin_cache=None,
    hadamard=None,
    *,
    is_rms_norm=True,
    is_neox_style=True,
    do_quant=True,
    dst_dtype=torch.int8,
    scale_dtype=torch.float32,
    hadamard_is_prepared=False,
    impl="auto",
):
    ...
```

## 功能说明

将 DSA Lightning Indexer K 链路前处理融合为单次算子调用，输出可直接写入 KV 池的连续 `[bs, 1, 128]` 张量：

1. **128 维 FP32 归一化**：支持 RMSNorm（`is_rms_norm=True`）或带可选 `norm_bias` 的 LayerNorm（`is_rms_norm=False`），归一化结果舍入至 BF16。
2. **可选 64 维部分旋转位置编码（Partial RoPE）**：对前 64 维在 FP32 下执行旋转编码（支持 NeoX 对半切分与交错奇偶维布局），后 64 维透传，旋转输出舍入至 BF16。
3. **可选 128 阶 BF16 Hadamard 变换与逐行对称 INT8 动态量化**：当 `do_quant=True` 且提供 `hadamard` 时先执行 `k_rot @ H`，随后将非零行缩放因子夹断至 `scale_dtype` 有限规范数范围 $[s_{\min}, s_{\max}] = [\operatorname{finfo}(\text{scale\_dtype}).\text{tiny},\, \operatorname{finfo}(\text{scale\_dtype}).\text{max}]$ 后执行逐行对称 INT8 量化（半整数远离零舍入，截断至 `[-127, 127]`）：

$$
s_b = \begin{cases}
\operatorname{clamp}\!\left(\dfrac{\max_j |Y_{b,j}|}{127},\, s_{\min},\, s_{\max}\right), & \max_j |Y_{b,j}| > 0 \\
1, & \text{otherwise}
\end{cases},
\qquad
Q_{b,j} = \operatorname{clamp}\!\left(\operatorname{round\_half\_away\_from\_zero}\!\left(\frac{Y_{b,j}}{s_b}\right), -127, 127\right)
$$

当 `do_quant=False` 时返回 `(k_bf16, None)`。输入张量保持只读。

## 参数与返回值

| 参数 | 类型 | Shape | Dtype | 默认值 | 描述与约束 |
| --- | --- | --- | --- | --- | --- |
| `k_proj` | `torch.Tensor` | `[bs, 128]` 或 `[bs, 1, 128]` | `torch.bfloat16` | 必填 | 投影后的单头 Key 激活张量。 |
| `norm_weight` | `torch.Tensor` | `[128]` | 浮点类型 | 必填 | 归一化逐通道缩放权重。 |
| `norm_bias` | `torch.Tensor` 或 `None` | `[128]` 或 — | 浮点类型 | `None` | LayerNorm 可选偏置；`is_rms_norm=True` 时忽略。 |
| `eps` | `float` | — | — | `1e-6` | 方差或均方根稳定项，须为有限正数。 |
| `positions` | `torch.Tensor` 或 `None` | `[bs]` 或 — | `torch.int32`、`torch.int64` | `None` | Token 位置索引；须与 `cos_sin_cache` 同时传入或同时为 `None`。 |
| `cos_sin_cache` | `torch.Tensor` 或 `None` | `[max_pos, >=64]` 或 — | 浮点类型 | `None` | 前 32 列为余弦值，第 `32:64` 列为正弦值。 |
| `hadamard` | `torch.Tensor` 或 `None` | `[128, 128]` 或 — | 浮点类型 | `None` | 可选 Hadamard 矩阵（内部按 BF16 计算）；`do_quant=False` 或为 `None` 时忽略。 |
| `is_rms_norm` | `bool` | — | — | `True` | `True` 使用 RMSNorm；`False` 使用 LayerNorm。 |
| `is_neox_style` | `bool` | — | — | `True` | `True` 表示 NeoX `[0:32, 32:64]` 布局；`False` 表示交错 `[0::2, 1::2]` 布局。 |
| `do_quant` | `bool` | — | — | `True` | 是否执行可选 Hadamard 变换与逐行对称 INT8 动态量化。 |
| `dst_dtype` | `torch.dtype` | — | — | `torch.int8` | 量化目标类型；`do_quant=True` 时仅支持 `torch.int8`。 |
| `scale_dtype` | `torch.dtype` | — | — | `torch.float32` | 量化缩放因子类型，支持 `torch.float16` 或 `torch.float32`。 |
| `hadamard_is_prepared` | `bool` | — | — | `False` | 在交错 RoPE 模式下，若 `hadamard` 行已预置换为 `[even_rope(32), odd_rope(32), nope(64)]`，设为 `True` 可省去运行期置换。 |
| `impl` | `str` | — | — | `"auto"` | 仅限关键字参数；可选 `"auto"`、`"triton"` 或 `"torch_native"`。 |

| 返回值 | 类型 | Shape | Dtype | 描述与约束 |
| --- | --- | --- | --- | --- |
| `k_out` | `torch.Tensor` | `[bs, 1, 128]` | `torch.int8`（`do_quant=True`）或 `torch.bfloat16` | 新分配的连续 Key 张量，与 `k_proj` 位于同一设备。 |
| `k_scale` | `torch.Tensor` 或 `None` | `[bs]` 或 — | `scale_dtype` | 每个 Token 的对称量化缩放因子（$\operatorname{clamp}(\max_j |Y_{b,j}| / 127, s_{\min}, s_{\max})$，全零行回退为 `1`）；`do_quant=False` 时为 `None`。 |

## triton 后端

- 按每块 16 个 Token（`16x128` Tile）并行处理，将每行 128 维一次性划分为 `[idx0(32), idx1(32), nope(64)]` 在寄存器内完成均值/方差归约，消除整行重复加载，随后衔接部分 RoPE、分段 2-D `tl.dot` Hadamard 与对称 INT8 量化。
- 输出连续缓冲区，KV 池离散写入由调用方在核外执行。

## torch_native 后端

- 基于纯 PyTorch 算子实现的独立参考后端（FP32 RMSNorm/LayerNorm -> BF16 舍入 -> FP32 部分 RoPE -> BF16 Hadamard 矩阵乘 -> FP32 对称 INT8 量化）。
- 受 BF16 矩阵乘累加顺序影响，在 INT8 半整数舍入边界附近与分段 `tl.dot` 可能存在 `±1` LSB 差异。

## 调用示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.indexer import fused_indexer_k_norm_rope_hadamard_quant

bs = 8
k_proj = torch.randn(bs, 128, device="npu", dtype=torch.bfloat16)
norm_w = torch.ones(128, device="npu", dtype=torch.float32)
norm_b = torch.zeros(128, device="npu", dtype=torch.float32)
positions = torch.arange(bs, device="npu", dtype=torch.int64)
cos_sin = torch.randn(64, 64, device="npu", dtype=torch.bfloat16)
hadamard = torch.eye(128, device="npu", dtype=torch.bfloat16)

k_int8, k_scale = fused_indexer_k_norm_rope_hadamard_quant(
    k_proj,
    norm_w,
    norm_b,
    1e-6,
    positions,
    cos_sin,
    hadamard,
    is_rms_norm=False,
    is_neox_style=False,
    impl="auto",
)
print(k_int8.shape, k_int8.dtype, k_scale.shape, k_scale.dtype)
```
