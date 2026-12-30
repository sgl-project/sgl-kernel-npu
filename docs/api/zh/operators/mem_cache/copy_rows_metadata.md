# copy_rows_metadata

## 硬件支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `triton` | 支持 | 支持 |
| `torch_native` | 支持 | 支持 |

在 Ascend A3（`Ascend910_9362`）、Ascend 950DT（`Ascend950DT_9572`）和 CANN 9.2.0 B050 上，6 个算子测试全部通过。用例覆盖 0、31、32、33、64 和 65 行，对拍 Triton 与 `torch_native` 生成的 CKV 和 KPE 源地址、目标地址、复制长度和描述符数量。非空用例还验证了行索引和有效掩码变化后的 Triton 图回放。A2 未验证。

## 接口

```python
from sgl_kernel_npu.operators.mem_cache import copy_rows_metadata

copy_rows_metadata(
    sources, destinations, source_rows, destination_rows, valid, *, impl="auto",
)
```

## 功能

为独立的 KV 复制操作生成 CKV 和 KPE 字节描述符。每个分量按输入行顺序生成 N 个描述符。算子读取各分量的基地址和行宽。

## 参数

| 参数 | 类型与形状 | 含义 |
| --- | --- | --- |
| `sources`、`destinations` | 两个张量 | CKV 和 KPE 存储，行连续，源与目标的分量字节宽度一致。复制完成前须保持底层分配有效。 |
| `source_rows`、`destination_rows` | int32/int64 [N] | 逻辑行索引。有效行索引须在对应分配范围内。 |
| `valid` | bool [N] | 行有效标记。无效行使用分量基地址和零长度。 |
| `impl` | str，默认 auto | auto 选择 triton。torch_native 为 eager 参考实现。 |

两个后端均用最后一维大小乘元素字节数计算行宽。描述符算子不读写 KV 行数据。

## 返回值

| 输出 | 类型与形状 | 含义 |
| --- | --- | --- |
| 源、目标地址 | int64 [2*N] | 描述符字节地址，CKV 在前，KPE 在后。 |
| lengths | int32 [2*N] | 复制长度，单位为字节。 |
| count | int32 [1] | 描述符数量，含无效行。 |

索引和元数据张量位于同一设备，输出也位于该设备。

## 示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.mem_cache import copy_rows_metadata

sources = tuple(torch.empty((4, width), dtype=torch.bfloat16, device="npu")
                for width in (512, 64))
destinations = tuple(torch.empty_like(tensor) for tensor in sources)
rows = torch.tensor([1, 3], dtype=torch.int32, device="npu")
valid = torch.tensor([True, False], device="npu")
src, dst, lengths, count = copy_rows_metadata(
    sources, destinations, rows, rows, valid, impl="auto",
)
assert lengths.tolist() == [1024, 0, 128, 0]
assert count.item() == 4
```
