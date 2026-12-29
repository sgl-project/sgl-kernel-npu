# engram_offload_dequant

## 芯片支持

| 实现 | arch22 | arch35 (Ascend 950) |
| --- | --- | --- |
| `triton` | 不支持 | 已注册，待实机验证 |
| `torch_native` | 不支持 | 已注册，待实机验证 |

## 函数原型

默认的 `impl="auto"` 与 `impl="triton"` 使用同一个入口，不会自动回退到 `torch_native`。

```python
from sgl_kernel_npu.operators.embedding import engram_offload_dequant

def engram_offload_dequant(staging, scale, ids, out, *, num_embed, impl="auto"):
    ...
```

## 功能说明

按查表顺序解码已经收集的 Engram 行。令 `j = t*C + c`，第 `d` 列的 E4M3FN 数值 `x` 来自 `staging[j*D + d]`。ID 仅用于选择缩放表行。若 `i = ids[t, c]` 超出 `[0, num_embed)`，则输出整行置零。

每 32 列共享一个 E8M0 字节 `e = scale[i, d // 32]`。在 FP32 下计算 `x * 2**(e - 127)`，再舍入为 BF16。指数 0 表示 `2**-127`。没有零点偏移或额外截断。输入使用有限编码，指数范围为 0 到 254。

## 参数与返回值

所有张量须位于同一张 NPU 上。各输出缓冲区须与输入及其他输出互不重叠。支持 `T=0`。

| 参数 | 类型及形状 | 默认值 | 说明与约束 |
| --- | --- | --- | --- |
| `staging` | uint8 `[T*C*D]` | 必填 | 按查表顺序连续存放的 E4M3FN 编码，不包含缩放因子。 |
| `scale` | uint8 `[num_embed, D/32]` | 必填 | 按逻辑 ID 排列的连续 E8M0 字节。 |
| `ids` | int64 `[T, C]` | 必填 | 缩放表行号，支持非连续分层切片。 |
| `out` | bfloat16 `[T, C, D]` | 必填 | 连续输出。`D` 须为不小于 32 的 2 的幂。 |
| `num_embed` | `int` | 必填 | 仅限关键字，缩放表行数，须为正数。 |
| `impl` | `str` | `"auto"` | 仅限关键字，可选 `"auto"`, `"triton"` 或 `"torch_native"`. |

| 返回值 | 类型 | 说明 |
| --- | --- | --- |
| `None` | `NoneType` | 原地写入 `out`。ID 为空时无写入。 |

## triton 后端

每个程序处理至多 512 列。更宽的行按 32 列缩放组对齐分块。测试用例包含 32 到 2048 的多种行宽。指数为 0 时先将编码对应的数值减半，再乘以 `2**-126`，避免使用次正规数作为缩放因子。

## torch_native 后端

在输入设备上选出所需的缩放表行，在 CPU 上通过 PyTorch FP8 转换和 `exp2` 解码，再将 BF16 结果复制回 NPU。参考实现须在图捕获外执行。

## 调用示例

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.embedding import engram_offload_dequant

ids = torch.tensor([[1, 0, -1]], dtype=torch.int64, device="npu")
staging = torch.full((3 * 32,), 0x38, dtype=torch.uint8, device="npu")
scale = torch.tensor([[127], [128]], dtype=torch.uint8, device="npu")
out = torch.empty((1, 3, 32), dtype=torch.bfloat16, device="npu")
engram_offload_dequant(staging, scale, ids, out, num_embed=2, impl="auto")
assert out[0, :, 0].tolist() == [2.0, 1.0, 0.0]
```
