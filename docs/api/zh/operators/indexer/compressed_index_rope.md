# compressed_index_rope

## 芯片支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `triton` | 不支持 | 支持 |
| `torch_native` | 不支持 | 支持 |

## 函数原型

```python
from sgl_kernel_npu.operators.indexer import compressed_index_rope

def compressed_index_rope(latent, positions, slots, cos_table, sin_table, *, impl="auto"):
    ...
```

## 功能说明

压缩 KV 与 Index-K 共用一次正余弦查表。对最后 64 个通道按相邻元素配对做旋转，前 D − 64 个通道原样复制。输入保持不变，T 可以为零。

## 参数与返回值

所有张量均位于同一张 Ascend 950 NPU 上。除非另有说明，输入张量应连续。

| 参数 | 类型 | 形状 | 数据类型 | 默认值 | 说明与约束 |
| --- | --- | --- | --- | --- | --- |
| `latent` | `torch.Tensor` | `[T, D]` | `bfloat16` | 必填 | 压缩后的 KV，`64 <= D <= 1024`。 |
| `positions` | `torch.Tensor` | `[T]` | `int32, int64` | 必填 | 位置超出 `[0, P)` 时读取第 0 行，并将输出槽位设为 -1。 |
| `slots` | `torch.Tensor` | `[T]` | `int32, int64` | 必填 | Index-K 写入槽位。填充值 -1 不改变查表位置。 |
| `cos_table` | `torch.Tensor` | `[P, 64]` | `float32` | 必填 | 余弦表，P > 0。每个系数连续重复两次。 |
| `sin_table` | `torch.Tensor` | `[P, 64]` | `float32` | 必填 | 同布局的正弦表。 |
| `impl` | `str` | — | — | `"auto"` | 仅限关键字参数。`"auto"` 选择 `"triton"`。 |

| 返回值 | 类型 | 形状 | 数据类型 | 说明与约束 |
| --- | --- | --- | --- | --- |
| `kv` | `torch.Tensor` | `[T, D]` | `bfloat16` | 旋转后的压缩 KV。 |
| `cos` | `torch.Tensor` | `[T, 64]` | `float32` | Index-K 使用的原始余弦行。 |
| `sin` | `torch.Tensor` | `[T, 64]` | `float32` | Index-K 使用的原始正弦行。 |
| `index_slots` | `torch.Tensor` | `[T]` | `int64` | 处理越界位置后的写入槽位。 |

## triton 后端

融合内核将 KV 旋转系数舍入为 BF16，用 FP32 计算并以 BF16 写回。Index-K 保留原始 FP32 系数。

## torch_native 后端

通过 PyTorch 查表并显式计算相邻通道旋转，供精度对比。

## 调用示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.indexer import compressed_index_rope

latent = torch.randn(3, 512, device="npu", dtype=torch.bfloat16)
positions = torch.tensor([2, 0, 5], device="npu", dtype=torch.int32)
slots = torch.tensor([7, -1, 9], device="npu", dtype=torch.int64)
angles = torch.randn(4, 32, dtype=torch.float32).repeat_interleave(2, -1)
kv, cos, sin, index_slots = compressed_index_rope(
    latent, positions, slots, angles.cos().npu(), angles.sin().npu(), impl="auto"
)
assert index_slots.tolist() == [7, -1, -1]
assert torch.equal(kv[:, :448], latent[:, :448])
```
