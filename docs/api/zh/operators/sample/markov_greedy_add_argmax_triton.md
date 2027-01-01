# markov_greedy_add_argmax_triton

## 芯片支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `triton` | 支持 | 支持 |
| `torch_native` | 支持 | 支持 |

默认 `impl="auto"` 与 `triton` 注册到同一入口。

## 函数原型

```python
from sgl_kernel_npu.operators.sample import markov_greedy_add_argmax_triton

def markov_greedy_add_argmax_triton(*, base_logits, bias, impl="auto"):
    ...
```

## 功能说明

融合计算 `(base_logits + bias).argmax(dim=-1)`，保留与 PyTorch 提升后数据类型一致的舍入行为，避免在 HBM 中落盘中间 `[B, V]` 张量。适用于外部已完成投影（例如在线 MXFP8 投影）的场景。最大值相同时取最小词表索引，NaN 优先于有限值并取第一个 NaN。

## 参数与返回值

| 参数 | 类型 | Shape / dtype | 默认值 | 描述与约束 |
| --- | --- | --- | --- | --- |
| `base_logits` | `torch.Tensor` | `[B, V]`，FP32/FP16/BF16 | 必填 | 基础 logits，`V > 0`，列步长为 1。 |
| `bias` | `torch.Tensor` | `[B, V]`，FP32/FP16/BF16 | 必填 | 预投影 Markov bias，shape 一致且列步长为 1。 |
| `impl` | `str` | — | `"auto"` | 可选 `"auto"`、`"triton"` 或 `"torch_native"`。 |

| 返回值 | 类型 | Shape / dtype | 描述 |
| --- | --- | --- | --- |
| `indices` | `torch.Tensor` | `[B]`，`torch.int64` | 在输入设备上新建的词表索引；`B` 可为 0。 |

## triton 后端

使用 Triton-Ascend 向量核融合执行逐行相加与 argmax，不将中间和张量写入 HBM。小 batch 场景按 4096 词表块切分并行后再归约以吃满向量核，大 batch 场景走持久单遍行扫描核并将行数标记为动态参数（消除不同 batch 下的重复编译）。在 Triton-Ascend 3.2 与 3.6 上均保证与 PyTorch 一致的混合精度舍入结果。

## torch_native 后端

直接调用 `torch.argmax(base_logits + bias, dim=-1)` 作为独立精度参考实现。

## 调用示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.sample import markov_greedy_add_argmax_triton

base_logits = torch.randn(16, 151936, dtype=torch.bfloat16, device="npu")
bias = torch.randn(16, 151936, dtype=torch.bfloat16, device="npu")
indices = markov_greedy_add_argmax_triton(base_logits=base_logits, bias=bias)
```
