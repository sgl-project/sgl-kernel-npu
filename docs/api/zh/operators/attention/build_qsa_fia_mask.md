# build_qsa_fia_mask

## 芯片支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `triton` | 支持 | 支持 |
| `torch_native` | 支持 | 支持 |

## 函数原型

```python
from sgl_kernel_npu.operators.attention import build_qsa_fia_mask

build_qsa_fia_mask(compact_indices, visible_lens, kv_length, mask_width, workspace, *, impl="auto")
```

`auto` 默认选择 `triton`。

## 功能说明

将逻辑块号转换为 FIA 的 token 掩码。将可见长度 L 限制在 [0, kv_length] 内，放行所有选中且块号小于 L // 4 的完整四元块，再放行位置 4 * (L // 4) 到 L − 1 的尾部 token。若该行没有选中 token，仅放行位置 0，并返回 False 标记供调用方清零输出。

## 参数与返回值

所有张量位于同一 NPU。

| 参数 | 类型与形状 | 含义与约束 |
| --- | --- | --- |
| `compact_indices` | int32 [T, K] | 每个 query 一行，跳过负数及不可见的块号。 Triton 每个 query 最多接收 512 个块号（K ≤ 512）。 |
| `visible_lens` | int32/int64 [T] | 连续的各行可见 token 数。 |
| `kv_length` | int | KV 的实际 token 数，须为正数。 |
| `mask_width` | int | 含补齐位置的输出列数，至少为 kv_length。 |
| `workspace` | QSAFIAMaskWorkspace | 在输入设备分配，至少容纳 T 行、T * round_up(mask_width, 32) 字节掩码和 round_up(K + 1, 8) 个更新列。 |
| `impl` | str | 仅限关键字，可选 `"auto"`、`"triton"`、`"torch_native"`。 |

| 返回值 | 含义 |
| --- | --- |
| bool [T, mask_width] | True 表示屏蔽此 token；复用工作区会覆盖这个视图。 |
| bool [T] | True 表示该行确实选中了 token。复用工作区前请消费结果。 |

## triton 后端

在当前流写入调用方的工作区。请在同一流按顺序复用。

## torch_native 后端

用 PyTorch 索引生成相同的布尔掩码。

## 调用示例

```python
import torch
from sgl_kernel_npu.operators.attention import QSAFIAMaskWorkspace, build_qsa_fia_mask

ids = torch.tensor([[1, -1]], device="npu", dtype=torch.int32)
visible = ids.new_tensor([10])
workspace = QSAFIAMaskWorkspace(ids.device, 1, 32, 8)
mask, selected = build_qsa_fia_mask(ids, visible, 10, 32, workspace)
assert (~mask[0]).nonzero().flatten().tolist() == [4, 5, 6, 7, 8, 9]
```
