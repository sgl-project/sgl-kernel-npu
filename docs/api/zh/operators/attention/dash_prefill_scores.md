# dash_prefill_scores

## 芯片支持

| 实现 | arch22 (2201) | arch35 (3510) |
| --- | --- | --- |
| `torch_native` | 支持 | 支持 |

`auto` 与 `torch_native` 是同一个实现；该分数准备辅助算子没有 Triton 实现。
NPU route 使用 torch matmul 计算 prefill 分数。

## 函数原型

```python
from sgl_kernel_npu.operators.attention import dash_prefill_scores

def dash_prefill_scores(
    *,
    idx_q,
    k_bar,
    block_table,
    req,
    keep,
    out,
    off,
    n,
    W,
    inv_sqrt_d,
    cu_seqlens_q_host,
    context_lens_host=None,
    seq_lens_host=None,
    block_size,
    local_blocks,
    impl="auto",
):
    ...
```

`impl` 是仅限关键字参数；`auto` 选择 `torch_native`。

## 功能说明

为 query 行 `[off, off + n)` 计算 DASH prefill 块分数并写入调用方持有的分块
缓冲。对每个请求计算一次 query 矩阵与 page summary 矩阵的乘积，并裁剪缩放后
的分数：

```text
score[q, b] = clamp(idx_q[q] @ k_bar[page(b)].T * inv_sqrt_d, -1e4, 1e4)
```

不被 `keep`（因果远端且仍在有效长度内的块）允许的列写入 `-1e9` 哨兵值。

## 参数与返回值

| 参数 | 类型 / shape | 说明 |
| --- | --- | --- |
| `idx_q` | Tensor `[total_q, D]`；FP16/BF16 | Query 索引向量。 |
| `k_bar` | Tensor `[num_pages, D]`；FP32 | Page summary key。 |
| `block_table` | Tensor `[num_requests, max_blocks]`；INT32/INT64 | 逻辑块到物理页的映射。 |
| `req` | Tensor `[total_q]`；INT32/INT64 | 每行 query 所属请求编号。为保持与 SGLang 接口一致而保留；当前 `torch_native` 实现按 `cu_seqlens_q_host` 分段，不使用该张量。 |
| `keep` | Tensor `[total_q, W]`；bool | 因果远端且有效长度的块掩码。 |
| `out` | Tensor `[n, W]`；FP32 | 原地写入的分数缓冲。 |
| `off` | int | 当前分块的第一行 query。 |
| `n` | int | 当前分块的 query 行数。 |
| `W` | int | 逻辑块宽度。 |
| `inv_sqrt_d` | float | 分数缩放系数。 |
| `cu_seqlens_q_host` | list[int] | host 侧累计 query 长度。 |
| `context_lens_host` | list[int] 或 None | 可选的 host 侧 prefix 长度；可用时按请求裁剪 score 宽度。 |
| `seq_lens_host` | list[int] 或 None | 可选的 host 侧有效 KV 长度；可用时按请求裁剪 score 宽度。 |
| `block_size` | int | 每个稀疏块的 token 数。 |
| `local_blocks` | int | 本地窗口块数。 |
| `impl` | str，仅限关键字，默认 `"auto"` | `auto` 或 `torch_native`。 |

算子返回 `None`，结果原地写入 `out`。

## torch_native 后端

独立的 torch 实现对每个请求计算一次 matmul，在 host 长度可用时裁剪 score
宽度，执行分数 clamp 并应用 `keep` 掩码。它是该分数准备辅助算子的唯一实现。

## 调用示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.attention import dash_prefill_scores

rows, dim, W, block_size = 2, 8, 2, 2
idx_q = torch.randn(rows, dim, device="npu", dtype=torch.bfloat16)
k_bar = torch.randn(2, dim, device="npu", dtype=torch.float32)
table = torch.tensor([[0, 1]], dtype=torch.int32, device="npu")
req = torch.zeros(rows, dtype=torch.int64, device="npu")
keep = torch.ones(rows, W, dtype=torch.bool, device="npu")
out = torch.empty(rows, W, device="npu", dtype=torch.float32)
dash_prefill_scores(
    idx_q=idx_q,
    k_bar=k_bar,
    block_table=table,
    req=req,
    keep=keep,
    out=out,
    off=0,
    n=rows,
    W=W,
    inv_sqrt_d=dim**-0.5,
    cu_seqlens_q_host=[0, rows],
    context_lens_host=[0],
    seq_lens_host=[rows],
    block_size=block_size,
    local_blocks=0,
)
```
