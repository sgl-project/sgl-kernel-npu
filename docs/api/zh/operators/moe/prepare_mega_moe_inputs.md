# prepare_mega_moe_inputs

## 硬件支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `triton` | 支持 | 未验证 |
| `torch_native` | 支持 | 未验证 |

## 函数签名

```python
from sgl_kernel_npu.operators.moe import prepare_mega_moe_inputs

prepare_mega_moe_inputs(hidden_states, topk_ids, topk_weights, *, capacity=None, weight_scale=1.0, impl="auto")
```

## 功能说明

准备 `mega_moe` 的激活和路由输入，不执行通信。仅当一行的全部专家编号非负、且缩放前至少一个权重非零时，该行才有效。将无效行和新增行的编号改为 `0..top_k-1`，权重置零。调用方必须保证有效行内的专家编号合法且不重复，专家数不少于 `top_k`。

## 参数与返回值

输入矩阵必须在同一设备，最后一维步长为 1，行间允许填充。

| 参数 | 类型与形状 | 说明 |
| --- | --- | --- |
| `hidden_states` | BF16 `[tokens, hidden]` | 输入激活，隐藏维度为 1 到 16384。 |
| `topk_ids` | int32 或 int64 `[tokens, top_k]` | 编号在 int32 范围内，`top_k` 为 1 到 16。 |
| `topk_weights` | BF16、FP16 或 FP32 `[tokens, top_k]` | 路由权重。 |
| `capacity` | int 或 None | 指定时按容量补齐，容量不能小于输入行数。省略时按本地行数输出。两种模式均支持 1 到 4096 个输出行。 |
| `weight_scale` | float | 有限 FP32 缩放因子。门控已缩放时保留默认值 1.0，避免重复缩放。 |
| `impl` | str | `auto` 选择 `triton`，`torch_native` 为参考实现。 |

返回连续的 BF16 激活、int32 编号、FP32 权重和掩码或 `None`。不修改输入。

- **容量布局**：返回 `capacity` 行和 int8 有效掩码，1 表示有效。保留所有已有激活，包括无效行；新增行激活清零。无需补齐和布局转换时，输出激活可以与输入共享存储。
- **本地布局**：返回 `max(tokens, 1)` 行，无效行激活清零，掩码为 `None`。空 rank 保留一行占位数据，以参与集合通信。

## triton 实现

非空输入一次启动完成路由、可选掩码和激活写入。容量已满且输入连续时不复制激活。空输入直接生成占位行。

## torch_native 实现

按行归约生成有效标记，通过 `where` 替换无效路由，再按需补齐张量。

## 示例

```python
import torch
from sgl_kernel_npu.operators.moe import prepare_mega_moe_inputs

states = torch.ones(2, 4096, device="npu", dtype=torch.bfloat16)
ids = torch.tensor([[3, 4], [5, -1]], device=states.device)
weights = torch.ones(2, 2, device=states.device)
activations, routes, scores, mask = prepare_mega_moe_inputs(states, ids, weights, capacity=4)
assert mask.tolist() == [1, 0, 0, 0]
```
