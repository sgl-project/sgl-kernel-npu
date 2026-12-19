# zero_invalid_attention_rows_

## 硬件支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `triton` | 支持 | 未验证 |
| `torch_native` | 支持 | 未验证 |

## 函数签名

```python
from sgl_kernel_npu.operators.attention import zero_invalid_attention_rows_

zero_invalid_attention_rows_(output, row_status, *, min_valid_slot=None, impl="auto")
```

## 功能说明

注意力计算后，原地清零无效查询行。调用方可以传入有效行掩码，也可以同时传入缓存槽位和有效槽位下限。算子不推断页大小。仅在缓存布局明确保留第 0 页时使用 `min_valid_slot=page_size`。

## 参数与返回值

| 参数 | 类型与形状 | 说明 |
| --- | --- | --- |
| `output` | BF16 或 FP16 `[tokens, heads, dim]` | 连续可写的输出。 |
| `row_status` | bool、int32 或 int64 `[tokens]` | 同设备的连续向量，不与 `output` 重叠。布尔值为真表示有效；整数槽号大于等于阈值时有效。 |
| `min_valid_slot` | int 或 None | 非负 int32，整数槽号必须指定，布尔掩码不允许指定。 |
| `impl` | str | `auto` 选择 `triton`，`torch_native` 为参考实现。 |

返回 `None`。有效行保持不变，输入为空时不启动内核。

## triton 实现

仅读取行状态，只向无效行写入零，不额外分配输出或临时掩码。

## torch_native 实现

通过广播行掩码调用 `masked_fill_` 原地清零。

## 示例

```python
import torch
from sgl_kernel_npu.operators.attention import zero_invalid_attention_rows_

output = torch.ones((2, 64, 512), dtype=torch.bfloat16, device="npu")
slots = torch.tensor([63, 64], device=output.device)
zero_invalid_attention_rows_(output, slots, min_valid_slot=64)
assert output[0, 0, 0].item() == 0 and output[1, 0, 0].item() == 1
```
