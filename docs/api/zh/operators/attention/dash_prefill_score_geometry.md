# dash_prefill_score_geometry

## 芯片支持

| 实现 | arch22 (2201) | arch35 (3510) |
| --- | --- | --- |
| `torch_native` | 支持 | 支持 |

`auto` 与 `torch_native` 是同一个实现；该几何辅助算子没有 Triton 实现。

## 函数原型

```python
from sgl_kernel_npu.operators.attention import dash_prefill_score_geometry

def dash_prefill_score_geometry(
    *,
    row2req,
    cu_seqlens_q,
    context_lens,
    seq_lens,
    W,
    block_size,
    local_blocks,
    impl="auto",
):
    ...
```

`impl` 是仅限关键字参数；`auto` 选择 `torch_native`。

## 功能说明

计算 NPU torch prefill 分数路径所需的逐 query 行几何信息，返回：

- `req`：每行 query 所属的请求编号；
- `keep`：`[total_q, W]` 的 bool 掩码，标记因果远端且仍在请求有效 KV 长度内的块列。

对请求 `r` 的第 `q` 行，令
`q_pos = context_lens[r] + (q - cu_seqlens_q[r])`，块编号为
`q_blk = q_pos // block_size`。当满足以下条件时，列 `b` 被允许：

```text
b <= q_blk - local_blocks
且
b * block_size < seq_lens[r]
```

几何信息只依赖 batch 元数据，不依赖某一层 DASH 的 query 或 page-summary 张量。
SGLang 在每个 prefill step 计算一次，并把得到的 `(req, keep)` 元组传给每个
`dash_prefill_scores` 调用。

## 参数与返回值

| 参数 | 类型 / shape | 说明 |
| --- | --- | --- |
| `row2req` | Tensor `[total_q]`；INT32/INT64 | 每行 query 所属的请求编号。 |
| `cu_seqlens_q` | Tensor `[num_requests + 1]`；INT32/INT64 | 累计 query 长度。 |
| `context_lens` | Tensor `[num_requests]`；INT32/INT64 | 查询前的 prefix 长度。 |
| `seq_lens` | Tensor `[num_requests]`；INT32/INT64 | 有效 KV 长度。 |
| `W` | int | 逻辑块宽度。 |
| `block_size` | int | 每个稀疏块的 token 数。 |
| `local_blocks` | int | 本地窗口块数。 |
| `impl` | str，仅限关键字，默认 `"auto"` | `auto` 或 `torch_native`。 |

返回元组 `(req, keep)`：

| 返回值 | 类型 / shape | 说明 |
| --- | --- | --- |
| `req` | Tensor `[total_q]`；INT64 | 每行 query 所属的请求编号。 |
| `keep` | Tensor `[total_q, W]`；bool | 因果远端且有效长度的块掩码。 |

## torch_native 后端

纯 torch 实现根据 `context_lens` 与 `cu_seqlens_q` 构造 `q_blk`，把块列比较广播
到 `W`，返回请求编号与掩码张量。它是该几何辅助算子的唯一实现。

## 调用示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.attention import dash_prefill_score_geometry

row2req = torch.tensor([0, 0, 1, 1, 1], dtype=torch.int64, device="npu")
cu = torch.tensor([0, 2, 5], dtype=torch.int64, device="npu")
context = torch.tensor([32, 64], dtype=torch.int64, device="npu")
seq = torch.tensor([34, 67], dtype=torch.int64, device="npu")
req, keep = dash_prefill_score_geometry(
    row2req=row2req,
    cu_seqlens_q=cu,
    context_lens=context,
    seq_lens=seq,
    W=8,
    block_size=32,
    local_blocks=1,
)
assert req.shape == (5,)
assert keep.shape == (5, 8)
```
