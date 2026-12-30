# transpose_groups

## 硬件支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `triton` | 支持 | 支持 |
| `torch_native` | 支持 | 支持 |

## 函数签名

```python
from sgl_kernel_npu.operators.data_move import transpose_groups

def transpose_groups(x, *, out, impl="auto"):
    ...
```

`auto` 选择 `triton`。

## 功能说明

交换前两维，保留组内通道顺序。可在通信前把同一组的行排到一起，也可在通信后将各组还原到对应行。

## 参数

输入和输出须连续、互不重叠，且位于同一张 NPU 上。各维度须为正，元素总数小于 `2**31`。

| 参数 | 类型 | 说明与约束 |
| --- | --- | --- |
| `x` | BF16 Tensor `[A,B,D]` | D 为不超过 1024 的 2 的幂。 |
| `out` | BF16 Tensor `[B,A,D]` | 预分配的目标缓冲区。 |
| `impl` | str | 默认 `auto`，也可选择 `triton` 或 `torch_native`。 |

## 返回值

| 返回值 | 类型 | 说明 |
| --- | --- | --- |
| `out` | BF16 Tensor `[B,A,D]` | 返回写入结果的原缓冲区，其中 `out[b,a,:] = x[a,b,:]`。 |

## triton

沿前两维中较长的一维分块，按目标布局直接写入连续的通道块。

## torch_native

通过 `out.copy_(x.transpose(0, 1))` 实现。

## 示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.data_move import transpose_groups

x = torch.randn(388, 4, 256, device="npu", dtype=torch.bfloat16)
out = x.new_empty(4, 388, 256)
transpose_groups(x, out=out)
torch.testing.assert_close(out, x.transpose(0, 1), rtol=0, atol=0)
```
