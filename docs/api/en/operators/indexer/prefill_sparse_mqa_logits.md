# prefill_sparse_mqa_logits

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `deepgemm` | Unsupported | Supported |
| `torch_native` | Unsupported | Supported |

## Signature

```python
from sgl_kernel_npu.operators.indexer import prefill_sparse_mqa_logits

def prefill_sparse_mqa_logits(q, scales, weights, kv, metadata, *, impl="auto"):
    ...
```

## Description

Score only the selected blocks for each query. Q and K denote dequantized MXFP4 vectors. For block size S and valid compact column j, the gathered key row is `t(r, j) = blocks[r, j // S] * S + starts[r] % S + j % S`.

$$
L_{r,j} = \sum_{h=0}^{H-1} w_{r,h} \max(0, Q_{r,h} \cdot K_{t(r,j)})
$$

The example selects seven full blocks of eight keys and the final three keys of a 75-key interval. Each row has 59 valid scores in 64 columns.

## Parameters and return value

Use contiguous tensors on the same Ascend 950 NPU.

| Parameter | Type | Shape | Dtype | Default | Description and constraints |
| --- | --- | --- | --- | --- | --- |
| `q` | `torch.Tensor` | `[R, H, 64]` | `uint8` | Required | Packed MXFP4 queries with 128 values per head. Use 4 to 32 heads in multiples of 4. |
| `scales` | `torch.Tensor` | `[R, H, 2, 2]` | `uint8` | Required | Four E8M0 scales per query head, one per group of 32 values. |
| `weights` | `torch.Tensor` | `[R, H]` | `bfloat16` | Required | One weight per head. Use `native_weights=True` with [fused_index_qw](fused_index_qw.md). |
| `kv` | `tuple[Tensor, Tensor]` | `[N, 64], [N, 4]` | `uint8` | Required | Packed keys and E8M0 scales from [gather_mqa_pages](gather_mqa_pages.md), including page tails. |
| `metadata` | `object` | — | — | Required | Output of [prefill_sparse_mqa_logits_metadata](prefill_sparse_mqa_logits_metadata.md) for the same R rows and N gathered keys. B is the block capacity and S is the block size. |
| `impl` | `str` | — | — | `"auto"` | Keyword-only. `"auto"` selects `"deepgemm"`. |

| Return value | Type | Shape | Dtype | Description and constraints |
| --- | --- | --- | --- | --- |
| `scores` | `torch.Tensor` | `[R, B * S]` | `bfloat16` | Scores in compact block order. Count only visible keys from selected blocks, including a possible partial final block. |

## deepgemm backend

DeepGEMM uses 16-bit output offsets. Require `1 <= B <= 4096` and `B * S < 65536`. The maximum B is 4096 for S = 8 and 4095 for S = 16.

Requires DeepGEMM-Ascend with `fp8_fp4_sparse_mqa_logits`. For Top-K, pass the compact lengths from [prepare_mqa_candidate_blocks](prepare_mqa_candidate_blocks.md) to [indexer_topk](indexer_topk.md). Convert the selected columns to logical token positions using [restore_mqa_indices](restore_mqa_indices.md) with the request-local blocks.

## torch_native backend

Reads the selected absolute blocks on CPU and skips padding and tokens beyond the causal boundary. Create metadata with `impl="torch_native"` as well. Use outside graph capture.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.indexer import (
    gather_mqa_pages,
    prefill_sparse_mqa_logits,
    prefill_sparse_mqa_logits_metadata,
)

cache = torch.full((4, 64 * 68), 0x22, dtype=torch.uint8, device="npu")
cache[:, 64 * 64:] = 127
pages = torch.tensor([1, 3, 1, 0], dtype=torch.int32, device="npu")
kv = gather_mqa_pages(cache, pages)
q = torch.full((2, 32, 64), 0x22, dtype=torch.uint8, device="npu")
scales = torch.full((2, 32, 2, 2), 127, dtype=torch.uint8, device="npu")
weights = torch.ones((2, 32), dtype=torch.bfloat16, device="npu")
starts = torch.tensor([0, 128], dtype=torch.int32, device="npu")
ends = starts + 75
local = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 9]], dtype=torch.int32, device="npu")
blocks = local + (starts // 8)[:, None]
plan = prefill_sparse_mqa_logits_metadata(starts, ends, kv[0].size(0), blocks, 8)
scores = prefill_sparse_mqa_logits(q, scales, weights, kv, plan, impl="deepgemm")
assert scores.shape == (2, 64)
visible = scores[:, :59]
```
