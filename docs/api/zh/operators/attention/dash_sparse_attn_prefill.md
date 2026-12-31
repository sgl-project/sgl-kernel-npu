# dash_sparse_attn_prefill

## 芯片支持

| 实现 | arch22 (2201) | arch35 (3510) |
| --- | --- | --- |
| `torch_native` | 支持 | 支持 |

`auto` 与 `torch_native` 是同一个实现；本算子没有 Triton prefill 实现。
`torch_native` 实现是 prefill attention 的参考实现（ground truth），因此 NPU
prefill 路径使用 torch 运算，而不是融合的 router/attention kernel。

## 函数原型

```python
from sgl_kernel_npu.operators.attention import dash_sparse_attn_prefill

def dash_sparse_attn_prefill(
    q,
    k_cache,
    v_cache,
    topk_idx,
    blk_bias,
    block_table,
    cu_seqlens_q,
    seq_lens,
    prefix_lens,
    max_query_len,
    num_kv_heads,
    sm_scale,
    output,
    local_blocks=0,
    sparse_block_size=32,
    cu_seqlens_q_host=None,
    prefix_lens_host=None,
    *,
    impl="auto",
):
    ...
```

`impl` 是仅限关键字参数；`auto` 选择 `torch_native`。

## 功能说明

基于分页 KV 的 DASH 块稀疏 prefill attention。对请求内的每个 query token，
算子关注：

- `topk_idx` 选中的远端逻辑块，并可叠加 `blk_bias` 提供的槽位偏置；
- 覆盖 `[q_pos - local_blocks * sparse_block_size + 1, q_pos]` 的本地窗口块，
  且不加偏置。

所有被选中的 key 一起做 softmax 归一化后与分页 value 相乘，结果原地写入
`output`。当前 NPU 实现仅支持 MHA（`num_heads == num_kv_heads`），并读取各头共享
的 router 行。
若某条 query 行没有任何可见 key（例如远端槽位全为 `-1` padding 且
`local_blocks == 0`），该输出行写为零。

## 参数与返回值

| 参数 | 类型 / shape | 说明 |
| --- | --- | --- |
| `q` | Tensor `[total_q, num_heads, head_dim]`；FP16/BF16 | Query 状态。 |
| `k_cache` | Tensor `[num_pages, sparse_block_size, num_kv_heads, head_dim]`；与 `q` 同 dtype | 分页 key。 |
| `v_cache` | 与 `k_cache` 同 shape/dtype | 分页 value。 |
| `topk_idx` | Tensor `[num_kv_heads, total_q, topk]`；INT32 | 选中的远端逻辑块；`-1` 为填充。各头共享 router 行。 |
| `blk_bias` | Tensor `[num_kv_heads, total_q, topk]`；FP32 或 None | 可选的远端槽位 log-prior 加性偏置。 |
| `block_table` | Tensor `[num_requests, max_blocks]`；INT32/INT64 | 逻辑块到物理页的映射。 |
| `cu_seqlens_q` | Tensor `[num_requests + 1]`；INT32/INT64 | 各请求 query 长度的累积和。 |
| `seq_lens` | Tensor `[num_requests]`；INT32/INT64 | 各请求有效 KV 长度。 |
| `prefix_lens` | Tensor `[num_requests]`；INT32/INT64 | 查询前的 prefix 长度。 |
| `max_query_len` | int | 单请求 query 长度上界。为保持与 SGLang 接口一致而保留；当前 `torch_native` 实现从 `cu_seqlens_q` 和 `prefix_lens` 推导 query 范围，不使用该参数。 |
| `num_kv_heads` | int | KV head 数；必须等于 `num_heads`。 |
| `sm_scale` | float | Softmax 缩放系数。 |
| `output` | Tensor `[total_q, num_heads, head_dim]`；与 `q` 同 dtype | 原地写入的输出。 |
| `local_blocks` | int，默认 `0` | 本地窗口块数。 |
| `sparse_block_size` | int，默认 `32` | 每页 token 数 / 稀疏块大小。 |
| `cu_seqlens_q_host` | list[int] 或 None | 可选的 host 侧累计 query 长度。 |
| `prefix_lens_host` | list[int] 或 None | 可选的 host 侧 prefix 长度。 |
| `impl` | str，仅限关键字，默认 `"auto"` | `auto` 或 `torch_native`。 |

算子返回 `None`，结果原地写入 `output`。

## torch_native 后端

独立的 torch 实现按请求和 query 分块，gather 到最后一个因果块为止的稠密逻辑块
前缀，应用远端与本地可见性掩码后原地写回。可传入 host 长度列表以避免逐层
device-to-host 同步。prefill 仅有该实现。

## 调用示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.attention import dash_sparse_attn_prefill

total_q, heads, dim = 2, 1, 8
block_size, pages = 2, 2
q = torch.randn(total_q, heads, dim, device="npu", dtype=torch.bfloat16)
k = torch.randn(pages, block_size, heads, dim, device="npu", dtype=torch.bfloat16)
v = torch.randn_like(k)
topk = torch.zeros(1, total_q, 1, dtype=torch.int32, device="npu")
table = torch.tensor([[0, 1]], dtype=torch.int32, device="npu")
cu = torch.tensor([0, total_q], dtype=torch.int32, device="npu")
seq = torch.tensor([3], dtype=torch.int32, device="npu")
prefix = torch.tensor([1], dtype=torch.int32, device="npu")
out = torch.empty_like(q)
dash_sparse_attn_prefill(
    q, k, v, topk, None, table, cu, seq, prefix, total_q, heads, 0.5, out,
    local_blocks=1, sparse_block_size=block_size,
)
```
