# prefill_mqa_logits

## 芯片支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `deepgemm` | 不支持 | 支持 |
| `torch_native` | 不支持 | 支持 |

## 函数原型

```python
from sgl_kernel_npu.operators.indexer import prefill_mqa_logits

def prefill_mqa_logits(q, scales, weights, kv, starts, ends, width, *, impl="auto"):
    ...
```

## 功能说明

为 R 个查询计算稠密 Prefill 得分。下式中的 Q 和 K 为 MXFP4 反量化后的向量。每个有效输出列 j 对应 `t(r, j) = starts[r] + j`。

$$
L_{r,j} = \sum_{h=0}^{H-1} w_{r,h} \max(0, Q_{r,h} \cdot K_{t(r,j)})
$$

每行第 0 列对应可见区间的第一个 K。示例中两行分别从收集后的第 0 行和第 128 行开始，各有 75 个有效列。

## 参数与返回值

所有输入张量都应连续，并位于同一张 Ascend 950 NPU 上。

| 参数 | 类型 | 形状 | 数据类型 | 默认值 | 说明与约束 |
| --- | --- | --- | --- | --- | --- |
| `q` | `torch.Tensor` | `[R, H, 64]` | `uint8` | 必填 | 每个头包含 128 个值的 MXFP4 打包查询。头数 H 为 4 的倍数，范围为 4 到 64。 |
| `scales` | `torch.Tensor` | `[R, H, 2, 2]` | `uint8` | 必填 | 每个查询头有 4 个 E8M0 缩放因子，每 32 个值共用一个。 |
| `weights` | `torch.Tensor` | `[R, H]` | `bfloat16` | 必填 | 每个查询头一个权重。调用 [fused_index_qw](fused_index_qw.md) 时设置 `native_weights=True`。 |
| `kv` | `tuple[Tensor, Tensor]` | `[N, 64], [N, 4]` | `uint8` | 必填 | [gather_mqa_pages](gather_mqa_pages.md) 返回的打包 K 和 E8M0 缩放因子，包含页尾填充。 |
| `starts` | `torch.Tensor` | `[R]` | `int32` | 必填 | 每个查询行在收集后的 K 中的起始偏移，包含该位置。 |
| `ends` | `torch.Tensor` | `[R]` | `int32` | 必填 | 结束偏移，不包含该位置。每行满足 `0 <= starts[r] <= ends[r] <= N`。 |
| `width` | `int` | — | — | 必填 | 输出宽度，必须为正且不小于所有行中最大的 `ends[r] - starts[r]`。 |
| `impl` | `str` | — | — | `"auto"` | 仅限关键字参数。`"auto"` 选择 `"deepgemm"`。 |

| 返回值 | 类型 | 形状 | 数据类型 | 说明与约束 |
| --- | --- | --- | --- | --- |
| `scores` | `torch.Tensor` | `[R, width]` | `bfloat16` | 第 r 行只有前 `ends[r] - starts[r]` 列有效。忽略其余填充列。 |

## deepgemm 后端

依赖 DeepGEMM-Ascend 的 `fp8_fp4_mqa_logits`。封装层将打包数据按 INT8 视图传入，将每两个缩放字节按 INT16 视图传入。调用 [indexer_topk](indexer_topk.md) 时使用 `ends - starts` 作为有效长度。

## torch_native 后端

在 CPU 上反量化收集的 K 和查询，在每行可见区间内打分并按 BF16 舍入。结果返回输入所在的 NPU，仅用于图捕获之外的精度对比。

## 调用示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.indexer import gather_mqa_pages, prefill_mqa_logits

cache = torch.full((4, 64 * 68), 0x22, dtype=torch.uint8, device="npu")
cache[:, 64 * 64:] = 127
pages = torch.tensor([1, 3, 1, 0], dtype=torch.int32, device="npu")
kv = gather_mqa_pages(cache, pages)
q = torch.full((2, 32, 64), 0x22, dtype=torch.uint8, device="npu")
scales = torch.full((2, 32, 2, 2), 127, dtype=torch.uint8, device="npu")
weights = torch.ones((2, 32), dtype=torch.bfloat16, device="npu")
starts = torch.tensor([0, 128], dtype=torch.int32, device="npu")
ends = starts + 75
scores = prefill_mqa_logits(q, scales, weights, kv, starts, ends, 512, impl="auto")
assert scores.shape == (2, 512)
visible = scores[:, :75]
```
