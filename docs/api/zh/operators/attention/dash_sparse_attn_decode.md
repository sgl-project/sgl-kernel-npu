# dash_sparse_attn_decode

## 芯片支持

| 实现 | arch22 (2201) | arch35 (3510) |
| --- | --- | --- |
| `triton` | 支持 | 支持 |
| `torch_native` | 支持 | 支持 |

`auto` 在张量形状满足 Triton 约束时优先使用 `triton`，否则回退到
`torch_native`。显式请求 `impl="triton"` 且形状不支持时会报错，而不是切换
后端。

## 函数原型

```python
from sgl_kernel_npu.operators.attention import dash_sparse_attn_decode

def dash_sparse_attn_decode(
    q,
    k_cache,
    v_cache,
    topk_idx,
    blk_bias,
    block_table,
    seq_lens,
    num_kv_heads,
    sm_scale,
    output,
    decode_query_len,
    local_blocks=0,
    sparse_block_size=32,
    real_topk=None,
    *,
    impl="auto",
):
    ...
```

`impl` 是仅限关键字参数。`auto` 优先 `triton`，形状不支持时回退
`torch_native`。

## 功能说明

基于分页 KV 的 DASH 块稀疏 decode attention，每个请求一个 query token
（`decode_query_len == 1`）。对每个请求和 KV head，远端逻辑块按 `topk_idx`
选择并可选叠加 `blk_bias`，本地窗口块不加偏置；所有被选中的远端和本地 key
通过 online softmax 归一化后原地写入 `output`。`topk_idx` 中 `-1` 表示填充。

Triton 路径要求每个 KV head 对应一个 query head（MHA）、`head_dim` 为
`[32, 256]` 内的 2 的幂、`sparse_block_size == 32`、`decode_query_len == 1`，
且各 head 共享 router 行（`topk_idx.stride(0) == 0`）。它还要求 router 槽位数
（经过可选的 `real_topk` 截断后）在 `[1, 64]` 内。给定 `real_topk` 时，
包括 `torch_native` 在内的所有实现都只读取前 `real_topk` 个 router 槽位。
更宽的 router 宽度回退 `torch_native`，显式 `impl="triton"` 则报错。
`torch_native` 支持 GQA，并作为超出上述约束形状的回退实现。

## 参数与返回值

| 参数 | 类型 / shape | 说明 |
| --- | --- | --- |
| `q` | Tensor `[total_q, num_heads, head_dim]`；FP16/BF16 | Decode query 状态。 |
| `k_cache` | Tensor `[num_pages, sparse_block_size, num_kv_heads, head_dim]`；与 `q` 同 dtype | 分页 key。 |
| `v_cache` | 与 `k_cache` 同 shape/dtype | 分页 value。 |
| `topk_idx` | Tensor `[num_kv_heads, total_q, topk]`；INT32 | 选中的逻辑块，`-1` 为填充；Triton 要求 head 维 stride 为 0。 |
| `blk_bias` | Tensor `[num_kv_heads, total_q, topk]`；FP32 或 None | 可选的远端槽位 log-prior 加性偏置。 |
| `block_table` | Tensor `[num_requests, max_blocks]`；INT32/INT64 | 逻辑块到物理页的映射。 |
| `seq_lens` | Tensor `[num_requests]`；INT32/INT64 | 各请求有效 KV 长度。 |
| `num_kv_heads` | int | KV head 数。 |
| `sm_scale` | float | Softmax 缩放系数。 |
| `output` | Tensor `[total_q, num_heads, head_dim]`；与 `q` 同 dtype | 原地写入的输出。 |
| `decode_query_len` | int | 每个请求的 query token 数；当前仅支持 `1`。 |
| `local_blocks` | int，默认 `0` | 本地窗口块数。 |
| `sparse_block_size` | int，默认 `32` | 每页 token 数 / 稀疏块大小。 |
| `real_topk` | int 或 None，默认 None | 可选的所有实现共同生效的有效 router 槽位数（忽略索引 `>= real_topk` 的槽位）；Triton 要求截断后槽位数在 `[1, 64]` 内。 |
| `impl` | str，仅限关键字，默认 `"auto"` | `auto`、`triton` 或 `torch_native`。 |

算子返回 `None`，结果原地写入 `output`。

## triton 后端

每个 `(request, KV head)` 对应一个 program，使用 Ascend 向量核流式读取选中的
page，并将本地窗口合并到 online-softmax 累加器。启动时直接向 kernel 传入各张量
stride（包括 `v_cache` 和 `seq_lens` 的 stride），并检查 router 行 stride、
MHA 布局、`v_cache` 与 `k_cache` 形状一致、head 维度、block size、router 共享约束
和有效槽位上限；kernel 按有效 router 槽位数做静态展开。

## torch_native 后端

独立的 torch 实现 gather 选中的 page，应用远端/本地掩码和可选偏置，将全
`-inf` 或填充行归一化为零后写回输出。支持 GQA，并作为精度参考实现。

## 调用示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.attention import dash_sparse_attn_decode

heads, dim, block_size, pages = 2, 32, 32, 2
q = torch.randn(1, heads, dim, device="npu", dtype=torch.bfloat16)
k = torch.randn(pages, block_size, heads, dim, device="npu", dtype=torch.bfloat16)
v = torch.randn_like(k)
topk = torch.tensor([[[0, 1]]], dtype=torch.int32, device="npu").expand(heads, 1, 2)
table = torch.tensor([[0, 1]], dtype=torch.int32, device="npu")
seq = torch.tensor([40], dtype=torch.int32, device="npu")
out = torch.empty_like(q)
dash_sparse_attn_decode(
    q, k, v, topk, None, table, seq, heads, 0.5, out, 1,
    local_blocks=1, sparse_block_size=block_size,
)
```
