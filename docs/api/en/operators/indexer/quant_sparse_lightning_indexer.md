# quant_sparse_lightning_indexer

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `auto` (compute and metadata) | Ascend A3, CANN 9.2.0 | Unsupported |
| `cann_ops_transformer_a3_int8` (compute and metadata) | Ascend A3, CANN 9.2.0 | Unsupported |
| `torch_native` (compute only) | CPU reference, accepts NPU inputs | CPU reference, device transfer unverified |

## Signature

```python
from sgl_kernel_npu.operators.indexer import (
    quant_sparse_lightning_indexer,
    quant_sparse_lightning_indexer_metadata,
)

def quant_sparse_lightning_indexer_metadata(
    num_heads_q, num_heads_k, head_dim, topk, quant_mode, *,
    candidate_block_length, candidate_block_size=8, impl="auto", **kwargs,
): ...
def quant_sparse_lightning_indexer(
    q, k, weights, q_scale, k_scale, topk, quant_mode, *,
    candidate_block_indices, candidate_block_length, candidate_block_size=8,
    impl="auto", **kwargs,
): ...
```

`auto` selects `cann_ops_transformer_a3_int8` for both functions. Unsupported devices and SDK versions raise an error. Select `torch_native` explicitly for a reference calculation.

## Description

A [source indexer](quant_lightning_indexer.md) publishes candidate blocks. Each consumer uses its own queries and weights to rank the keys in those blocks. Block `b` represents logical positions `8b` through `8b+7`. The page table maps these positions to physical keys.

For query `t`, consider only the first `candidate_block_length[t,0]` block IDs. Discard keys beyond the sequence length or the causal boundary. For each remaining key `j`, compute

```text
Q[t,h] = float(q[t,h]) * q_scale[t,h]
K[j]   = float(k[page,slot,0]) * k_scale[page,slot,0]
score(t,j) = sum_h weights[t,h] * max(0, dot(Q[t,h], K[j]))
```

Return the `topk` highest-scoring positions. The operation reads the input tensors without modifying them.

## Parameters

The table covers the TND query and paged key path. `T` counts query rows across `B` requests, `H` counts query heads, `P` counts physical pages, and `S` is the number of keys per page. Use contiguous tensors on one NPU for the CANN implementation. The example uses the DeepSeek-V4.1 dimensions.

| Argument | Type and default | Meaning and constraints |
| --- | --- | --- |
| `num_heads_q`, `num_heads_k`, `head_dim` | Required integers, metadata | Query heads `H`, one shared key head, and head width 128. The example uses `H=32`. |
| `q`, `k` | Required INT8 tensors, compute | `q[T,H,128]`, `k[P,S,1,128]`. |
| `weights`, `q_scale`, `k_scale` | Required FP16 tensors, compute | Head weights and query scales `[T,H]`, key scales `[P,S,1]`. |
| `topk`, `quant_mode` | Required integers | Match both calls. Use `512` and `2` for the A3 INT8 path shown here. |
| `candidate_block_indices` | Required INT32 tensor, compute | `[T,1,2048]` logical block IDs. Only the valid prefix of each row participates. |
| `candidate_block_length` | Required INT32 tensor | `[T,1]` valid block counts in `[0,2048]`. Supply the same counts to metadata and compute. |
| `candidate_block_size` | Integer, `8` | Fixed at 8 logical keys per block, independent of `S`. |
| `impl` | String, `"auto"` | Keyword-only implementation selector. |

The following options are passed through `**kwargs`. Set the layouts and mask explicitly for this path.

| Keyword | Type and default | Meaning and constraints |
| --- | --- | --- |
| `layout_q`, `layout_k` | Strings, `None` for metadata and `"BSND"` for compute in CANN | Pass `"TND"` and `"PA_BBND"` for both calls. |
| `cu_seqlens_q`, `seqused_k` | INT32 tensors, `None` | Required here. Cumulative query offsets `[B+1]` starting at zero and used key lengths `[B]`. |
| `batch_size` | Integer, `None`, metadata | Set to `B`. |
| `block_table` | INT32 tensor, `None`, compute | Required for paged keys. `[B, max_pages]` maps each request's logical pages to physical pages. |
| `mask_mode`, `cmp_ratio` | Integers, `None` for metadata and `0`, `1` for compute in CANN | Use `3` for causal attention and `1` for C1. Mode `0` has no causal mask. |
| `cmp_residual_k` | INT32 tensor, `None` | `[B]` unpaired token counts when the compression ratio exceeds one. |
| `metadata` | INT32 tensor, `None`, compute | Pass the consumer schedule generated for these lengths. |
| `max_seqlen_q`, `max_seqlen_k` | Integers, `None` for metadata | Optional length bounds. Compute accepts `max_seqlen_q` with default `-1`. |
| `cu_seqlens_k`, `seqused_q`, `output_idx_offset` | Tensors, `None` | Leave unset for the illustrated path. `output_idx_offset` is compute-only. |
| `return_value` | Integer, `0`, compute | A3 supports indices only. |

## Return value

| Function | Result | Meaning |
| --- | --- | --- |
| Metadata | INT32 `[1024]` on the NPU | Opaque scheduling data for this consumer invocation. |
| Compute | `(indices, values)` on the query device | INT32 `[T,1,topk]` logical positions with `-1` padding and an empty BF16 tensor `[0]`. The index order is unspecified. |

## cann_ops_transformer_a3_int8

Both entries use the CANN 9.2.0 DSV4 bundle. Build the consumer schedule from the current source lengths. Reusing a source schedule or a previous batch's lengths can change the set of keys visited.

## torch_native

The eager correctness reference gathers logical candidates through the page table and scores them in FP32 on CPU. It accepts TND queries, PA_BBND keys, mask modes 0 and 3, and no output offsets. It ignores device scheduling data and returns results on the query device. There is no reference metadata kernel.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.indexer import (
    quant_sparse_lightning_indexer,
    quant_sparse_lightning_indexer_metadata,
)

device = "npu"
q = torch.ones((1, 32, 128), dtype=torch.int8, device=device)
k = torch.ones((9, 64, 1, 128), dtype=torch.int8, device=device)
weights = torch.ones((1, 32), dtype=torch.float16, device=device)
k_scale = torch.ones((9, 64, 1), dtype=torch.float16, device=device)
blocks = torch.full((1, 1, 2048), -1, dtype=torch.int32, device=device)
blocks[0, 0, :64] = torch.arange(1, 65, dtype=torch.int32, device=device)
blocks[0, 0, 64] = 0
common = dict(
    candidate_block_length=torch.tensor([[64]], dtype=torch.int32, device=device),
    cu_seqlens_q=torch.tensor([0, 1], dtype=torch.int32, device=device),
    seqused_k=torch.tensor([520], dtype=torch.int32, device=device),
    layout_q="TND", layout_k="PA_BBND", mask_mode=3, cmp_ratio=1,
)
meta = quant_sparse_lightning_indexer_metadata(
    32, 1, 128, 512, 2, batch_size=1, **common,
)
indices, values = quant_sparse_lightning_indexer(
    q, k, weights, torch.ones_like(weights), k_scale, 512, 2,
    candidate_block_indices=blocks, metadata=meta, impl="auto",
    block_table=torch.arange(9, dtype=torch.int32, device=device).view(1, 9),
    **common,
)
assert torch.equal(indices.cpu().flatten().sort().values, torch.arange(8, 520, dtype=torch.int32, device="cpu"))
assert values.numel() == 0
```

The first 64 entries select exactly 512 keys. Block 0 lies outside the valid prefix, so positions 0 through 7 must be absent.
