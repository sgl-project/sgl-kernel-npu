# prefill_mqa_logits

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `deepgemm` | Unsupported | Supported |
| `torch_native` | Unsupported | Supported |

## Signature

```python
from sgl_kernel_npu.operators.indexer import prefill_mqa_logits

def prefill_mqa_logits(q, scales, weights, kv, starts, ends, width, *, impl="auto"):
    ...
```

## Description

Compute dense prefill scores for R queries. Q and K below denote the dequantized MXFP4 vectors. For each valid output column j, `t(r, j) = starts[r] + j`.

$$
L_{r,j} = \sum_{h=0}^{H-1} w_{r,h} \max(0, Q_{r,h} \cdot K_{t(r,j)})
$$

Column zero always corresponds to the first key of the row's visible interval. In the example, the two rows start at gathered keys 0 and 128 and each has 75 valid columns.

## Parameters and return value

Use contiguous tensors on the same Ascend 950 NPU.

| Parameter | Type | Shape | Dtype | Default | Description and constraints |
| --- | --- | --- | --- | --- | --- |
| `q` | `torch.Tensor` | `[R, H, 64]` | `uint8` | Required | Packed MXFP4 queries with 128 values per head. Use 4 to 64 heads in multiples of 4. |
| `scales` | `torch.Tensor` | `[R, H, 2, 2]` | `uint8` | Required | Four E8M0 scales per query head, one per group of 32 values. |
| `weights` | `torch.Tensor` | `[R, H]` | `bfloat16` | Required | One weight per head. Use `native_weights=True` with [fused_index_qw](fused_index_qw.md). |
| `kv` | `tuple[Tensor, Tensor]` | `[N, 64], [N, 4]` | `uint8` | Required | Packed keys and E8M0 scales from [gather_mqa_pages](gather_mqa_pages.md), including page tails. |
| `starts` | `torch.Tensor` | `[R]` | `int32` | Required | Inclusive offsets into the gathered keys, one per query row. |
| `ends` | `torch.Tensor` | `[R]` | `int32` | Required | Exclusive offsets. Each row satisfies `0 <= starts[r] <= ends[r] <= N`. |
| `width` | `int` | — | — | Required | Positive output width covering the largest `ends[r] - starts[r]`. |
| `impl` | `str` | — | — | `"auto"` | Keyword-only. `"auto"` selects `"deepgemm"`. |

| Return value | Type | Shape | Dtype | Description and constraints |
| --- | --- | --- | --- | --- |
| `scores` | `torch.Tensor` | `[R, width]` | `bfloat16` | Only the first `ends[r] - starts[r]` columns of row r are valid. Ignore padding. |

## deepgemm backend

Requires DeepGEMM-Ascend with `fp8_fp4_mqa_logits`. The wrapper reinterprets packed bytes as INT8 data and INT16 scale pairs. Pass `ends - starts` as the valid lengths to [indexer_topk](indexer_topk.md).

## torch_native backend

Dequantizes the gathered keys and queries on CPU and scores each visible interval with BF16 rounding. The result is returned on the input NPU. Use outside graph capture.

## Example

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
