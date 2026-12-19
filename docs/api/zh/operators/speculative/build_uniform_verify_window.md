# build_uniform_verify_window

## 硬件支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `triton` | 支持 | 未验证 |
| `torch_native` | 支持 | 未验证 |

## 函数签名

```python
from sgl_kernel_npu.operators.speculative import build_uniform_verify_window

build_uniform_verify_window(req_pool_indices, req_to_token, prefix_lens, bonus_tokens, *, positions_out, anchor_out, impl="auto")
```

## 功能说明

在生成草稿前准备等宽验证窗口。与变长验证不同，此时尚不知道草稿 token。对请求 `i` 的第 `j` 列，把 `prefix_lens[i] + j` 写到 `positions_out[i, j]`，从对应请求行读取该位置的虚拟缓存槽号，并将 `bonus_tokens[i]` 写到 `anchor_out[i, 0]`。不修改草稿的其他列，不进行物理页映射。

## 参数和返回值

所有张量必须位于同一设备。输出矩阵的列步长为正，行之间不能重叠，两个输出分别使用独立于彼此和输入的存储。只读输入支持非连续步长。

| 参数 | 类型和形状 | 含义 |
| --- | --- | --- |
| `req_pool_indices` | int32/int64 `[B]` | 请求行号。 |
| `req_to_token` | int32 `[R, S]` | 非空虚拟槽位表。 |
| `prefix_lens` | int32/int64 `[B]` | 每行验证起始位置。 |
| `bonus_tokens` | int32/int64 `[B]` | 草稿锚点。 |
| `positions_out` | int64 `[B, W]` | 待写入的位置，`1 <= W <= 64`。 |
| `anchor_out` | int64 `[B, D]` | 草稿缓冲，`D >= 1`，与 `W` 无须相等。 |
| `impl` | str | `auto` 选用 `triton`，`torch_native` 为参考实现。 |

返回按请求排列的连续 int32 向量 `[B * W]`。越界行或列对应的槽号为零，位置本身不裁剪。

## 示例

```python
import torch
from sgl_kernel_npu.operators.speculative import build_uniform_verify_window

table = torch.tensor([[8, 9, 10]], dtype=torch.int32, device="npu")
positions = table.new_empty((1, 2), dtype=torch.int64)
anchors = positions.new_full((1, 3), -1)
slots = build_uniform_verify_window(
    table.new_tensor([0]), table, table.new_tensor([1]), table.new_tensor([42]),
    positions_out=positions, anchor_out=anchors,
)
assert slots.tolist() == [9, 10]
assert positions.tolist() == [[1, 2]]
assert anchors.tolist() == [[42, -1, -1]]
```
