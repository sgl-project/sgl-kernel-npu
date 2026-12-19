# dynamic_eplb_map

## 芯片支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `triton` | 已在 A3 验证 | 待真机验证 |
| `torch_native` | 已在 A3 验证 | 待真机验证 |

## 函数原型

```python
from sgl_kernel_npu.operators.moe import dynamic_eplb_map

def dynamic_eplb_map(
    topk_ids, topk_weights, logical_to_physical, replica_counts, *,
    rank_invariant=False, samples=None, num_token_non_padded=None,
    count_buf=None, replica_offsets=None, impl="auto",
): ...
```

`auto` 选择 `triton`，不自动回退。

## 功能说明

在 Top-K 选出**路由专家的逻辑 ID** 后、追加共享专家槽前执行动态副本映射。算子不做 gate 或基于概率的路由，不对物理 ID 二次映射，也不生成随机数、缩放权重或管理专家布局。

对 token 行 `r` 的第 `j` 个槽，令 `e = topk_ids[r, j]`。补齐行的 `-1` 按 PyTorch 负索引规则指向最后一个逻辑专家。按行确定副本时取 `u = r`，否则取 `u = samples[r * K + j]`。物理 ID 为 `logical_to_physical[e, u % replica_counts[e]]`。

紧凑表按逻辑专家顺序拼接每行有效前缀，并传入 `replica_offsets`（`replica_counts` 的排他前缀和）。等价查表为 `logical_to_physical[replica_offsets[e] + u % replica_counts[e]]`。只在布局变化时打包，不在每次路由时打包。图回放前必须将物理 ID、副本数和偏移一起原地刷新；无法保证时使用稠密表。

所有行均做映射。补齐行保留映射后的 ID，只将权重清零。传入 `count_buf` 时，每个有效槽给对应的物理专家计数加一，包含重复 ID 和零权重槽。调用方不能对同一批路由重复记账。

## 参数与返回值

所有张量须位于同一设备。`T` 是 token 数（可为零），`K` 是路由宽度，`L` 是逻辑专家数，`C` 是表宽，`P` 是物理专家数。矩阵末维步幅须为 1，行间允许留空。调用方保证表内容、取值范围和存储独立性，不将设备值拷回主机做校验。

| 参数 | 类型 | 含义与限制 |
| --- | --- | --- |
| `topk_ids` | Tensor | int32 `[T, K]`，`1 <= K <= 16`，ID 在 `[0, L)` 内，补齐行可为 `-1`。 |
| `topk_weights` | Tensor | float32 `[T, K]`，仅用于推理。 |
| `logical_to_physical` | Tensor | int32 或 int64 `[L, C]`，`L, C > 0`；或连续紧凑向量 `[P]`，`1 <= L <= P <= 512`。物理 ID 须在 `[0, P)` 内且能用 int32 表示。 |
| `replica_counts` | Tensor | 连续 int32 或 int64 `[L]`；各项均为正数，稠密表每项不超过 `C`，紧凑表各项合计为 `P`。 |
| `replica_offsets` | Tensor 或 None | 紧凑表各行起点，连续 int32 `[L]`。稠密表默认为 `None`。 |
| `rank_invariant` | bool | 默认 `False`。为 `True` 时按 token 行号选副本，不允许传 `samples`。 |
| `samples` | Tensor 或 None | 连续 int32 `[T * K]`，行优先排列的 `[0, 65536)` 随机样本，**包含补齐行**。默认 `None`，`rank_invariant=False` 时必传。 |
| `num_token_non_padded` | Tensor 或 None | 仅含一个 int32 或 int64 值，范围 `[0, T]`。默认 `None` 表示所有行有效。 |
| `count_buf` | Tensor 或 None | 连续 int32 `[P]`，`P > 0`。原地累加，不清零，不得和输入共享存储。默认 `None` 表示不计数。 |
| `impl` | str | `auto`（默认）、`triton` 或 `torch_native`。 |

| 返回值 | 类型 | 含义 |
| --- | --- | --- |
| `physical_ids` | Tensor | 新分配的 int32 `[T, K]` 物理专家 ID。 |
| `weights` | Tensor | 新分配的 float32 `[T, K]` 权重，补齐行已清零。 |

## triton

一次 NPU 核启动完成副本选择、权重清零和可选的 int32 原子累加。关闭计数时不做原子更新。矩阵元素偏移使用有符号 int32。空批返回空输出，不修改计数。

## torch_native

独立的 PyTorch 参考实现采用高级索引、掩码和 `scatter_add_`。对比时需使用相同样本，并为两个实现准备初值相同、存储独立的计数缓冲区。

## 调用示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.moe import dynamic_eplb_map

ids = torch.tensor([[0, 1], [1, -1]], dtype=torch.int32, device="npu")
weights = torch.ones_like(ids, dtype=torch.float32)
mapping = torch.tensor([[2, 0], [1, -1]], dtype=torch.int32, device="npu")
replicas = torch.tensor([2, 1], dtype=torch.int32, device="npu")
counter = torch.zeros(3, dtype=torch.int32, device="npu")
options = dict(
    samples=torch.tensor([1, 7, 8, 9], dtype=torch.int32, device="npu"),
    num_token_non_padded=torch.tensor([1], dtype=torch.int32, device="npu"),
)
args = (ids, weights, mapping, replicas)
out = dynamic_eplb_map(*args, **options, count_buf=counter)
ref = dynamic_eplb_map(*args, **options, impl="torch_native")
torch.testing.assert_close(out, ref, rtol=0, atol=0)
assert counter.cpu().tolist() == [1, 1, 0]
```
