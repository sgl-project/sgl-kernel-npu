# prefill_plan

## 硬件支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `triton` | 支持 | 支持 |
| `torch_native` | 支持 | 支持 |

在 Ascend A3（`Ascend910_9362`）、Ascend 950DT（`Ascend950DT_9572`）和 CANN 9.2.0 B050 上，5 个算子测试全部通过。用例覆盖 `int32` 和 `int64` 请求表、紧凑和填充的当前 KV，验证了 Triton 与 `torch_native` 的数值一致性，以及输入变化后的 Triton 图回放。另行运行的 `torch_native` eager 零 token 用例也通过。A2 未验证。

## 接口

```python
from sgl_kernel_npu.operators.mem_cache import prefill_plan

prefill_plan(
    requests, lengths, table, total, max_length, request_rows, context_len, *,
    current_metadata=None, current_valid=None, max_current_width=0, impl="auto",
)
```

## 功能

生成紧凑的 host KV gather 计划，并可选择生成当前设备 KV 的 gather 映射。负请求槽位和非正长度不占输出行。

## 参数

| 参数 | 类型与形状 | 含义 |
| --- | --- | --- |
| `requests`、`lengths` | int32/int64 [B] | 请求槽位和可见长度。 |
| `table` | int32/int64 [请求行数, 上下文长度] | Host 物理行索引。请求和位置索引裁剪到声明的表边界。 |
| `total`、`max_length` | int | 有效长度之和，以及任一有效长度的上界。 |
| `request_rows`、`context_len` | int | 请求表内的正数边界。 |
| `current_metadata` | 连续 int64 [4*B]，默认 None | 四个依次存放的 [B] 向量，即紧凑起点、前缀、扩展长度和分配宽度。 |
| `current_valid` | bool [N]，默认 None | 当前行的有效标记，包含填充。与 current_metadata 一起传入。 |
| `max_current_width` | int，默认 0 | 单个请求的当前 KV 分配宽度上界。 |
| `impl` | str，默认 auto | auto 选择 triton。torch_native 为 eager 参考实现。 |

当前 KV 的分段须连续存放。对于槽位为正的有效请求，前缀与扩展长度之和不得超过可见长度。调用方提供总长度与宽度上界，Triton 可直接启动，无需同步读取设备数据。

## 返回值

| 输出 | 类型与形状 | 含义 |
| --- | --- | --- |
| source、destination | int64 [total] | Host 物理行和紧凑目标索引。 |
| valid | bool [total] | 紧凑 host 行的有效标记。 |
| mapping | tuple 或 None | 提供当前数据时返回当前源、目标（int64 [N]）、有效标记（bool [N]）和 host gather 掩码（bool [total]）。 |

索引和元数据张量位于同一设备，输出也位于该设备。

## 示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.mem_cache import prefill_plan

request = torch.tensor([1], dtype=torch.int32, device="npu")
length = torch.tensor([2], dtype=torch.int32, device="npu")
table = torch.tensor([[0, 0], [9, 12]], dtype=torch.int32, device="npu")
source, destination, valid, mapping = prefill_plan(
    request, length, table, 2, 2, 2, 2, impl="auto",
)
assert source.tolist() == [9, 12]
```
