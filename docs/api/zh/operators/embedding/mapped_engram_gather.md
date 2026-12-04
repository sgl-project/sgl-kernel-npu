# mapped_engram_gather

## 芯片支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `triton` | 支持 | 不支持 |
| `torch_native` | 支持 | 不支持 |

该算子仅支持 A3（arch22）：A5 的 engram 卸载走 MemFabric entry_gather 路径，arch35 上
所有实现均报告为不可用，相关测试用例会自动跳过。

## 函数原型

```python
from sgl_kernel_npu.operators.embedding import mapped_engram_gather

def mapped_engram_gather(bases, ids, rows_per_owner, num_rows, dim, group, fp8, *, impl="auto"):
    ...
```

## 功能说明

按地址收集 engram 表行并反量化为 bf16。表存储按 owner 分片，每个 owner 一个基地址，查询只触碰命中 id 所属 owner 的区域，因此 `bases` 可以指向 MemFabric 映射的宿主内存。每个表行为 `dim` 字节负载（INT8 或 E4M3FN）加 `dim // group` 字节 E8M0 块缩放：

- E4M3FN 按位显式解码（覆盖子规格数与 NaN 编码）；E8M0 缩放字节 0 编码 2**-126，字节 255 编码 NaN。
- 反量化在 FP32 完成后舍入一次到 bf16。
- `ids` 超出 `[0, num_rows)` 的值产生全零行。
- `bases` 两种形式：int64 地址张量（每个 owner 一个地址，仅 `triton` 后端支持，对应 MemFabric 映射宿主内存），或 uint8 存储张量 `[num_owners, rows_per_owner, dim + dim // group]`（两种后端均支持）。

## 参数与返回值

| 参数 | 类型 | Shape / dtype | 默认值 | 描述与约束 |
| --- | --- | --- | --- | --- |
| `bases` | `torch.Tensor` | `[num_owners]` int64 地址，或 `[num_owners, rows_per_owner, dim + dim // group]` uint8 | 必填 | NPU 上、与 `ids` 同设备；地址形式仅 `triton` 支持。 |
| `ids` | `torch.Tensor` | `[T, C]`，`torch.int32`/`torch.int64` | 必填 | NPU 上，支持非连续步长。 |
| `rows_per_owner` | `int` | — | 必填 | 每 owner 的表行数，≥ 1。 |
| `num_rows` | `int` | — | 必填 | 有效表行数，≥ 0。 |
| `dim` | `int` | — | 必填 | 负载字节宽度，2 的幂。 |
| `group` | `int` | — | 必填 | 缩放块大小，必须整除 `dim`。 |
| `fp8` | `bool` | — | 必填 | True 解码 E4M3FN，False 解码 INT8。 |
| `impl` | `str` | — | `"auto"` | 可选 `"auto"`、`"triton"` 或 `"torch_native"`。 |

| 返回值 | 类型 | Shape / dtype | 描述 |
| --- | --- | --- | --- |
| `rows` | `torch.Tensor` | `[*ids.shape, dim]`，`torch.bfloat16` | 在输入设备上新建。 |

## triton 后端

单 kernel 逐行处理：读 id、定位 owner 地址、按字节读负载与缩放并解码。要求 `dim` 为 2 的幂、`group` 整除 `dim`、`bases` 覆盖 `ceil(num_rows / rows_per_owner)` 个 owner。

## torch_native 后端

仅支持 uint8 存储形式的 `bases`：torch 高级索引收集行后按位解码（E4M3FN 与 kernel 相同的整数位解码，不依赖 FP8 dtype 转换），地址形式不可用。

## 调用示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.embedding import mapped_engram_gather

table = torch.randint(0, 256, (4, 250, 66), dtype=torch.uint8, device="npu")
ids = torch.randint(0, 1000, (2, 4), dtype=torch.int64, device="npu")
rows = mapped_engram_gather(table, ids, 250, 1000, 64, 32, fp8=True)
```
