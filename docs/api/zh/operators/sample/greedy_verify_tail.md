# greedy_verify_tail

## 芯片支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `triton` | 支持 | 未验证 |
| `torch_native` | 支持 | 未验证 |

## 函数原型

```python
from sgl_kernel_npu.operators.sample import greedy_verify_tail

greedy_verify_tail(candidates, target_predict, draft_tokens, prefix_lens, *, impl="auto")
```

## 功能说明

使用已经确定的全局目标 token ID，逐行比较 `candidates[:, 1:]` 与 `target_predict[:, :-1]`，只接受连续匹配的前缀。在首个不匹配处写入目标 token；全部匹配时追加最后一个目标 token。后续列清零。本算子不执行采样、跨卡同步、模拟接受、长度截断或 KV 写入。

## 参数和返回值

所有输入位于同一设备。token 矩阵列步长为 1，行步长可不同。`B` 可为零，`2 <= W <= 16`。

| 参数 | 类型和形状 | 含义 |
| --- | --- | --- |
| `candidates` | int64 `[B, W]` | 当前 token 及用于比较的草稿序列。 |
| `target_predict` | int64 `[B, W]` | 目标模型各位置的贪心预测。 |
| `draft_tokens` | int64 `[B, W-1]` | 接受前缀的输出来源，通常为 `candidates[:, 1:]`。 |
| `prefix_lens` | int32 或 int64 `[B]` | 验证前的序列长度。 |
| `impl` | str | 默认 `auto` 使用 `triton`，`torch_native` 为参考实现。 |

依次返回六个新张量：匹配的草稿数（int32）、奖励 token（int64）、全零截断数（int32）、含奖励 token 的接受长度（int32）、更新后的序列长度（同前缀类型）及输出 token（int64）。前五项形状为 `[B]`，最后一项为 `[B, W]`。更新后的长度应在前缀数据类型的范围内。

## 示例

```python
import torch
from sgl_kernel_npu.operators.sample import greedy_verify_tail

ids = torch.tensor([[10, 11, 12, 13]], device="npu")
target = torch.tensor([[11, 24, 13, 14]], device="npu")
prefix = torch.tensor([50], device="npu")
correct, bonus, trim, accepted, updated, tokens = greedy_verify_tail(ids, target, ids[:, 1:], prefix)
assert tokens.tolist() == [[11, 24, 0, 0]]
assert updated.tolist() == [52]
```
