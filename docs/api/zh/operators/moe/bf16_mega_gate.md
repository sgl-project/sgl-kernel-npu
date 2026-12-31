# bf16_mega_gate

## 硬件支持

| impl | arch22 | arch35 |
| --- | --- | --- |
| `auto` | 不支持 | 支持 |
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

在 arch35 上，`auto` 选择 `deep_gemm`，首次调用时加载单独安装的 DeepGEMM-Ascend。

## 功能说明

计算 `s = sqrt(softplus(x @ weight.T))`。普通行按 `s + bias` 选取前 K 个专家，图像行改用 `image_bias`，固定路由行直接读取逻辑 ID。只对选中的原始分数归一化，再乘路由缩放系数。无效行优先返回 ID -1 和权重 0。

## 参数与返回值

所有张量须连续且位于同一张 NPU 上。T 为 token 数，H 为隐藏层宽度，E 为专家数，R 为最大副本数。

| 参数 | 默认值 | 类型、形状与约束 |
| --- | --- | --- |
| `x` | 必填 | BF16 NPU 张量 `[T,H]`。T ≤ 2²⁰，H 为 128 的正整数倍。 |
| `weight` | 必填 | BF16 路由权重 `[E,H]`。E 为 4 的整数倍，取值范围为 4 到 512。 |
| `topk` | 必填 | 整数 K，取值范围为 `[1, min(E, 32)]`。 |
| `bias` | `None` | FP32 张量 `[E]`，仅用于选择专家。 |
| `routed_scaling_factor` | `1.0` | 有限浮点数，在归一化后乘到路由权重上。 |
| `mask` | `None` | 布尔张量 `[T]`，True 表示有效 token。 |
| `image_bias` | `None` | FP32 张量 `[E]`，在图像行上替代 `bias`。 |
| `image_token_mask` | `None` | 布尔张量 `[T]`，与 `image_bias` 同时提供。 |
| `fix_routing_mask` | `None` | 布尔张量 `[T]`，为 True 的行从 `unmapped_topk_idx` 读取固定 ID。 |
| `unmapped_topk_idx` | `None` | int64 张量 `[T,K]`，固定路由时必填。物理映射前写回所有行的逻辑 ID。 |
| `to_physical_map` | `None` | int32 张量 `[E,R]`，记录逻辑专家对应的物理副本 ID。 |
| `logical_count` | `None` | int32 张量 `[E]`，每个专家的副本数在 `[1,R]` 内。与 `to_physical_map` 同时提供。 |
| `ep_rank` | `0` | 非负整数，指定选择副本时使用的专家并行 rank。 |
| `out` | `None` | 预分配的两个输出张量，规格见返回值表。ID 缓冲区与 `unmapped_topk_idx` 不得重叠。 |
| `impl` | `"auto"` | 字符串，可选 `auto`、`deep_gemm` 或 `torch_native`。 |

按 `(ids, weights)` 的顺序返回。若提供 `out`，结果直接写入对应的两个张量。

| 返回值 | 类型 | Shape | Dtype | 描述 |
| --- | --- | --- | --- | --- |
| `ids` | `torch.Tensor` | `[T,K]` | `torch.int64` | 逻辑专家 ID，启用映射时为物理专家 ID。无效行填 -1。 |
| `weights` | `torch.Tensor` | `[T,K]` | `torch.float32` | 归一化并缩放后的路由权重。无效行填 0。 |

## deep_gemm

使用 `bf16_mega_gate`，共享专家由调用方另行处理。相同分数在选择边界处的顺序未定义。固定路由的 ID 必须有效。逻辑 ID 缓冲区与输出 ID 不能重叠，否则映射后无法同时保留两个结果。

## torch_native

PyTorch 参考实现用 `(row * 23333 + ep_rank) % count` 选择副本，其中 `count` 是当前逻辑专家的有效副本数。乘数 23333 与 DeepGEMM-Ascend 的 `mega_gate.hpp` 保持一致，确保两个实现选中同一个物理专家。

## 调用示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.moe import bf16_mega_gate

x = torch.ones((1, 5120), device="npu", dtype=torch.bfloat16)
w = torch.randn((384, 5120), device="npu", dtype=x.dtype)
ids, weights = bf16_mega_gate(x, w, 6, impl="auto")
```
