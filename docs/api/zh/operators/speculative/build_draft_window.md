# build_draft_window

## 芯片支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `triton` | 已在 A3 验证 | 待真机验证 |
| `torch_native` | 已在 A3 验证 | 待真机验证 |

## 函数原型

```python
from sgl_kernel_npu.operators.speculative import build_draft_window

def build_draft_window(
    seq_lens, window_size, block_size, *, valid_from=None, impl="auto"
): ...
```

`auto` 选择 `triton`，不会自动切换到参考实现。

## 功能说明

为 DSpark draft 的块内非因果注意力生成逻辑 KV 位置。同一请求的每个 query 都可见相同的历史滑窗和**整个**新增块。算子不做物理环形槽翻译，不打包 target verify 输入，也不刷新图中的补齐行。

设已提交长度为 `n`，可读起点为 `v`（默认 0），窗口为 `W`，块宽为 `D`。令 `start = min(n, max(0, n - W, v))`，依次写入左闭右开区间 `[start, n + D)`，剩余列填 `-1`。`n > 0` 时有效长度为 `n - start + D`，否则为 `0`。过期下界 `v > n` 只清空历史窗口，不丢弃新增块。`n = 0` 时仍写入块位置，消费端必须使用有效长度。

## 参数与返回值

所有张量位于同一设备。调用方保证逻辑位置非负且可用 int32 表示，包括草稿块最后一个位置。输入不被修改。`B` 表示请求数，`K = 128 * ceil((W + D) / 128)`。

| 参数 | 类型 | 含义与限制 |
| --- | --- | --- |
| `seq_lens` | Tensor | 连续 int32 或 int64 `[B]`，已提交长度。允许 `B = 0`。 |
| `window_size` | int | `W >= 0`，历史窗口上限。 |
| `block_size` | int | `D >= 1`，且 `W + D <= 512`。 |
| `valid_from` | Tensor 或 None | 可选的连续 int32 或 int64 `[B]`，按请求顺序取出的可读起点。默认 `None`。 |
| `impl` | str | `auto`（默认）、`triton` 或 `torch_native`。 |

| 返回值 | 类型 | 含义 |
| --- | --- | --- |
| `positions` | Tensor | 连续 int32 `[B * D, K]`，按请求排列，每个请求重复 `D` 行。 |
| `lengths` | Tensor | 连续 int32 `[B * D]`，每个 query 行的有效长度。 |

## triton

在一次 NPU 核启动中计算可见范围并生成两个输出。并行程序数不超过设备的向量核数。空批不启动内核。位置张量元素数不得超过 `2**31 - 1`。

## torch_native

PyTorch 参考实现按请求计算起点，屏蔽补齐列，再为每个草稿 query 重复对应行。

## 调用示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.speculative import build_draft_window

prefix = torch.tensor([9, 7, 0], dtype=torch.int32, device="npu")
lower = torch.tensor([6, 11, 0], dtype=torch.int64, device="npu")
positions, lengths = build_draft_window(prefix, 4, 2, valid_from=lower)
reference = build_draft_window(prefix, 4, 2, valid_from=lower, impl="torch_native")
torch.testing.assert_close((positions, lengths), reference, rtol=0, atol=0)
assert lengths.cpu().tolist() == [5, 5, 2, 2, 0, 0]
```
