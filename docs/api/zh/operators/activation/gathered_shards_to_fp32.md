# gathered_shards_to_fp32

## 芯片支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `triton` | 支持 | 支持 |
| `torch_native` | 支持 | 支持 |

## 函数原型

省略 `impl` 或传入 `"auto"` 时选择 `"triton"`，不会自动回退到其他后端。

```python
from sgl_kernel_npu.operators.activation import gathered_shards_to_fp32

def gathered_shards_to_fp32(gathered, output, *, impl="auto"):
    ...
```

## 功能说明

将 rank-major 排列的词表分片张量 `[world, num_tokens, shard_width]` 单趟融合完成
重排（permute）、裁剪（crop 到 `vocab_size`）并转换为 FP32，原地写入 vocab-major
布局的 `output`（`[num_rows, vocab_size]`）。

在 SGLang 中，`LogitsProcessor`（`gathered_shards_to_float32`）和 `--lm-head-vp-size`
（`row_all_to_all`）使用该算子避免多趟全词表 HBM 拷贝。

## 参数与返回值

| 参数 | 类型 | 形状 | 数据类型 | 默认值 | 说明与约束 |
| --- | --- | --- | --- | --- | --- |
| `gathered` | `torch.Tensor` | `[world, num_tokens, shard_width]` | `torch.bfloat16`、`torch.float16`、`torch.float32` | 必填 | NPU 上 rank-major 排列的词表分片张量。 |
| `output` | `torch.Tensor` | `[num_rows, vocab_size]` | `torch.float32` | 必填 | 同 NPU 上预分配的行连续（`stride(1) == 1`）FP32 输出张量，需满足 `num_rows <= num_tokens` 且 `vocab_size <= world * shard_width`。 |
| `impl` | `str` | — | — | `"auto"` | 仅限关键字；可选 `"auto"`、`"triton"`、`"torch_native"`。`auto` 选择 Triton。 |

| 返回值 | 类型 | 形状 | 数据类型 | 说明与约束 |
| --- | --- | --- | --- | --- |
| `output` | `torch.Tensor` | `[num_rows, vocab_size]` | `torch.float32` | 返回原地写入后的 `output` 张量。当 `num_rows == 0` 或 `vocab_size == 0` 时直接返回。 |

维度不合法、`output` 非 FP32 或非行连续、或 `num_rows` / `vocab_size` 越界时抛出 `ValueError`。

## triton 后端

- 通过 `get_device_properties()` 动态获取物理 `num_vectorcore`，以持久化 1D Grid 单波调度。
- 按 `(row, shard)` 切分并以 `BLOCK_SIZE=16384` 执行 100% 连续向量 DMA 读写，避免跨分片非连续取址。

## torch_native 后端

- 使用 PyTorch `permute`、`reshape`、切片、`.float()` 和 `output.copy_()` 实现。

## 调用示例

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.activation import gathered_shards_to_fp32

gathered = torch.randn((8, 16, 16160), device="npu", dtype=torch.bfloat16)
out = torch.empty((16, 129280), device="npu", dtype=torch.float32)
y = gathered_shards_to_fp32(gathered, out)
ref = gathered_shards_to_fp32(gathered, torch.empty_like(out), impl="torch_native")
torch.testing.assert_close(y, ref, rtol=0, atol=0)
```
