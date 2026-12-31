# engram_verify_hash

## 硬件支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `auto` / `triton` | Triton | Triton |
| `torch_native` | 张量参考实现 | 张量参考实现 |

该表描述实现范围，不代表硬件验证结果。

## 函数签名

```python
from sgl_kernel_npu.operators.embedding import engram_verify_hash

def engram_verify_hash(
    input_ids, positions, req_slots, history, token_map, multipliers, primes,
    offsets, pad_id, *, image_token_id=None, mm_pad_shift=None, impl="auto",
):
    ...
```

## 功能说明

在目标模型等宽验证阶段计算 Engram 嵌入表行号。每个请求连续提供 4 到 8 个词元。
块内向前回溯不足时从 `history[req_slots]` 读取，不跨到上一个请求的块。
算子只读历史，调用方应在接受结果确定后再提交已接受的词元。
不用于变长验证、预填充或解码。

## 输入与输出

所有张量须连续且位于同一设备。`T` 是词元总数，`B` 是请求数。空批返回空输出。
除大整数图像占位符外，索引、位置与缓冲区元素数量须在 int32 范围内。

| 输入 | 类型和形状 | 含义 |
| --- | --- | --- |
| `input_ids`、`positions` | int32 或 int64 `[T]` | 按请求排列的词表 ID 与绝对位置 |
| `req_slots` | int32 或 int64 `[B]` | 有效非负历史行号，允许重复 |
| `history` | int32 `[rows, 3]` | 历史词元，从旧到新排列 |
| `token_map` | int64 `[vocab]` | 从词表 ID 到压缩 ID 的映射 |
| `multipliers` | int64 `[2, 4]` | 各层从新到旧的非负乘数，乘积不可超出 int64 范围 |
| `primes`、`offsets` | int64 `[2, 3, 8]`、`[2, 24]` | 各层各头的正除数和表起点 |
| `pad_id` | int | 已压缩的填充 ID |
| `image_token_id`、`mm_pad_shift` | 可选 int | 启用图像处理时指定词表内的图像 ID 和词表外的 int32 阈值 |

在转换为 int32 **之前**，将大于等于 `mm_pad_shift` 的词元归一化为 `image_token_id`。
图像会阻断当前及更早的回溯；受阻和越过序列起点的词元使用 `pad_id`。
每个 n-gram 对前 n 个乘积求异或，按各头的除数取余后加上偏移。
输出为 int64 `[T, 2, 24]`，依次对应二元、三元、四元组，各 8 个头。

## 示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.embedding import engram_verify_hash

with torch.device("npu"):
    args = (
        torch.arange(6), torch.arange(6), torch.tensor([0]),
        torch.zeros(1, 3, dtype=torch.int32), torch.arange(32),
        torch.arange(1, 9).view(2, 4), torch.full((2, 3, 8), 101),
        torch.arange(24).repeat(2, 1) * 101, 0,
    )
    ids = engram_verify_hash(*args)
    assert ids.shape == (6, 2, 24)
    torch.testing.assert_close(ids, engram_verify_hash(*args, impl="torch_native"))
```
