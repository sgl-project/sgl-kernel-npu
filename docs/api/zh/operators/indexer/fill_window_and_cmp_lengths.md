# fill_window_and_cmp_lengths

## 芯片支持

| 实现 | arch22 | arch35 (Ascend 950) |
| --- | --- | --- |
| `triton` | 不支持 | 已注册，待实机验证 |
| `torch_native` | 不支持 | 已注册，待实机验证 |

## 函数原型

默认的 `impl="auto"` 与 `impl="triton"` 使用同一个入口，不会自动回退到 `torch_native`。

```python
from sgl_kernel_npu.operators.indexer import fill_window_and_cmp_lengths

def fill_window_and_cmp_lengths(
    *,
    positions,
    win_indices,
    win_lengths,
    index_topk,
    live_mask=None,
    floor=None,
    cmp_c1=None,
    cmp_c2=None,
    emit_unclamped=False,
    impl="auto",
):
    ...
```

## 功能说明

生成 DeepSeek V4.1 的 Prefill 元数据。对每个位置 `p`，令 `end = max(p + 1, 0)`，`start = max(0, end - W, floor)`。省略下界时取 0。按升序写入区间 `[start, end)` 中的索引，右侧用 `-1` 补齐。窗口长度为 `max(end - start, 0)`。

对提供输出缓冲区的压缩比 `r`（1 或 2），计算 `raw[r] = end // r` 并写入 `min(raw[r], index_topk)`。窗口下界不影响压缩长度。非活动行的索引全部置为 `-1`，各输出缓冲区中的长度置零。返回的原始长度不受掩码和上限影响。

## 参数与返回值

所有张量须位于同一张 NPU 上。各输出缓冲区须与输入及其他输出互不重叠。支持 `T=0`。

| 参数 | 类型及形状 | 默认值 | 说明与约束 |
| --- | --- | --- | --- |
| `positions` | int32 / int64 `[T]` | 必填 | 从 0 开始的位置，负位置视为空行。`p+1` 须在 int32 范围内。 |
| `win_indices` | int32 `[T, 1, W]` | 必填 | 连续窗口索引，`1 <= W <= 1024`。 |
| `win_lengths` | int32 `[T, 1]` | 必填 | 连续输出，记录有效窗口索引数。 |
| `index_topk` | `int` | 必填 | 压缩长度的非负 int32 上限。 |
| `live_mask` | bool `[T]` 或 `None` | `None` | 真值表示活动行。省略时所有行均为活动行。 |
| `floor` | int32 / int64 `[T]` 或 `None` | `None` | 每行窗口起点的下界。 |
| `cmp_c1` | int32 `[T, 1]` 或 `None` | `None` | 压缩比 1 的连续输出，省略时跳过。 |
| `cmp_c2` | int32 `[T, 1]` 或 `None` | `None` | 压缩比 2 的连续输出，省略时跳过。 |
| `emit_unclamped` | `bool` | `False` | 返回已提供缓冲区的各压缩比对应的原始长度。 |
| `impl` | `str` | `"auto"` | 仅限关键字，可选 `"auto"`, `"triton"` 或 `"torch_native"`. |

| 返回值 | 类型 | 说明 |
| --- | --- | --- |
| `raw` | `dict[int, torch.Tensor]` | 默认返回空字典。开启后，键为已提供缓冲区的压缩比，值为同一张 NPU 上的 int32 `[T]` 张量。所有传入的输出缓冲区均原地更新。 |

## triton 后端

位置、掩码和下界输入不连续时，先转换为连续张量。将分块宽度向上补齐到不小于 16 的 2 的幂，再调整行数，使补齐后的每块最多包含 4096 个元素。空批次不启动内核。

## torch_native 后端

通过 PyTorch 张量广播生成窗口索引，分别计算各压缩比的长度，用于核对输出缓冲区和返回的字典。

## 调用示例

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.indexer import fill_window_and_cmp_lengths

positions = torch.tensor([1, 5, 8], dtype=torch.int64, device="npu")
live = torch.tensor([True, True, False], device="npu")
indices = torch.empty((3, 1, 3), dtype=torch.int32, device="npu")
lengths = torch.empty((3, 1), dtype=torch.int32, device="npu")
c2 = torch.empty_like(lengths)
raw = fill_window_and_cmp_lengths(
    positions=positions, live_mask=live, win_indices=indices, win_lengths=lengths,
    cmp_c2=c2, index_topk=2, emit_unclamped=True, impl="auto",
)
assert indices[:, 0].tolist() == [[0, 1, -1], [3, 4, 5], [-1, -1, -1]]
assert lengths.flatten().tolist() == [2, 3, 0]
assert c2.flatten().tolist() == [1, 2, 0]
assert raw[2].tolist() == [1, 3, 4]
```
