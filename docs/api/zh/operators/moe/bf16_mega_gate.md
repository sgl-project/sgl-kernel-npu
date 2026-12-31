# bf16_mega_gate

## 硬件支持

| impl | arch22 | arch35 |
| --- | --- | --- |
| `auto` | 不支持 | `deep_gemm` |
| `deep_gemm` | 不支持 | 支持 |
| `torch_native` | 不支持 | 支持 |

## 函数原型

```python
from sgl_kernel_npu.operators.moe import bf16_mega_gate

bf16_mega_gate(x, weight, topk, *, bias=None, routed_scaling_factor=1.0, mask=None,
    image_bias=None, image_token_mask=None, fix_routing_mask=None,
    unmapped_topk_idx=None, to_physical_map=None, logical_count=None, ep_rank=0,
    out=None, impl='auto')
```

`auto` 在首次调用时加载单独安装的 DeepGEMM-Ascend。

## 功能说明

计算 `s = sqrt(softplus(x @ weight.T))`。普通行按 `s + bias` 选取前 K 个专家，图像行改用 `image_bias`，固定路由行直接读取逻辑 ID。只对选中的原始分数归一化，再乘路由缩放系数。无效行优先返回 ID -1 和权重 0。

## 参数与返回值

所有 Tensor 在同一 NPU，默认连续。T 为行数，H 为隐藏维度，E 为专家数，R 为副本上限。

| 参数 | 类型、形状和约束 |
| --- | --- |
| `x`、`weight` | BF16 `[T,H]`、`[E,H]`。H 为 128 的正倍数，E 为 4 的正倍数且不超过 512，0 ≤ T ≤ 2²⁰ |
| `topk` | 整数 K，1 至 min(E, 32) |
| `bias`、`routed_scaling_factor` | 可选 FP32 `[E]`，默认无偏置。有限浮点系数，默认 1 |
| `mask` | 可选 bool `[T]`，真表示有效 |
| `image_bias`、`image_token_mask` | 同时传入 FP32 `[E]` 和 bool `[T]`，默认均为空 |
| `fix_routing_mask`、`unmapped_topk_idx` | 可选 bool `[T]`。固定行从 int64 `[T,K]` 读取逻辑 ID。若提供该缓冲区，所有行都会写回映射前的 ID |
| `to_physical_map`、`logical_count`、`ep_rank` | 可选配对 int32 `[E,R]`、`[E]`，有效副本数在 [1,R] 内。非负 EP rank 默认 0 |
| `out`、返回值 | 可选输出对。按顺序返回 int64 ID 和 FP32 权重，均为 `[T,K]`。提供 `out` 时直接写入 |
| `impl` | 字符串，默认 `auto` |

## deep_gemm

使用 `bf16_mega_gate`，共享专家由调用方另行处理。相同分数在选择边界处的顺序未定义。固定路由的 ID 必须有效。逻辑 ID 缓冲区与输出 ID 不能重叠，否则映射后无法同时保留两个结果。

## torch_native

用独立的 PyTorch 运算计算参考结果。副本编号为 `(行号 × 23333 + ep_rank) % 有效副本数`。

## 调用示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.moe import bf16_mega_gate

x = torch.ones((1, 5120), device="npu", dtype=torch.bfloat16)
w = torch.randn((384, 5120), device="npu", dtype=x.dtype)
ids, weights = bf16_mega_gate(x, w, 6, impl="auto")
```
