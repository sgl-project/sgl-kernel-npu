# paged_mqa_logits

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `deep_gemm` | Unsupported | Supported |
| `torch_native` | Unsupported | Supported |

## Signature

```python
from sgl_kernel_npu.operators.indexer import paged_mqa_logits

def paged_mqa_logits(q, kv_cache, weights, context_lens, block_table, request_ids, *, impl="auto"): ...
```

`auto` selects `deep_gemm` on arch35.

## Description

Read keys in logical page order. Each score is `sum_h weights[h] * relu(dot(q[h], key))`. The rectified dot product and each head accumulation round to BF16. The caller provides valid lengths and page IDs on device.

A pair contains data and scales. Store E4M3FN as FP8 or pack two E2M1 values per int8, low nibble first. Each group of 32 channels shares one UE8M0 byte (multiply by `2**(byte-127)`). View adjacent bytes as int16, giving a scale shape with the same leading dimensions and final dimension D/64.

## Parameters

Pass contiguous tensors on the same NPU.

| Name | Type | Description |
| --- | --- | --- |
| `q` | pair | Logical `[T,1,H,D]`, D = 64 or 128. H is a multiple of 4 in 4–64. |
| `kv_cache` | uint8 Tensor | `[P,S,1,W+D/32]`, S = 64 or 128. Each page stores **all** S key rows followed by **all** scale rows. Each key uses W bytes (D for FP8 or D/2 for FP4). |
| `weights` | BF16 Tensor | `[T,H]` head weights. |
| `context_lens` | int32 Tensor | `[T,1]`, valid keys per query in `[0,N*S]`. The scheduler uses the last query's length for the whole request, so it must be the maximum for that request. |
| `block_table` | int32 Tensor | `[T,N]`, logical to physical page IDs in `[0,P)`. |
| `request_ids` | int32 Tensor | `[T]`, consecutive queries of one request share its ID and page mapping. |
| `impl` | str | `"auto"` (default), `"deep_gemm"` or `"torch_native"`. |

## Returns

| Name | Description |
| --- | --- |
| `output` | BF16 `[T,N*S]`. Read only the first `context_lens[i,0]` columns of row i. Row stride may include padding. |

## deep_gemm

Build and install [sgl-deepgemm-ascend](../../../../../python/deep_gemm/operators.md) from this repository. The backend loads it on first use and calls `fp8_fp4_paged_mqa_logits`.

## torch_native

The reference computes on CPU and returns the result on the input NPU. Select it explicitly for correctness checks.

## Example

```python
import torch
from sgl_kernel_npu.operators.indexer import paged_mqa_logits

q = torch.randn(4, 1, 8, 128).to(torch.float8_e4m3fn).npu()
sf = torch.full((4, 1, 8, 4), 127, dtype=torch.uint8).view(torch.int16).npu()
data = torch.randn(2, 128, 128).to(q.dtype).view(torch.uint8)
scales = torch.full((2, 128, 4), 127, dtype=torch.uint8)
cache = torch.cat((data.flatten(1), scales.flatten(1)), 1).view(2, 128, 1, 132).npu()
w = torch.ones(4, 8, device="npu", dtype=torch.bfloat16)
lengths = torch.full((4, 1), 256, device="npu", dtype=torch.int32)
table = torch.tensor([[1, 0]] * 4, device="npu", dtype=torch.int32)
ids = torch.arange(4, device="npu", dtype=torch.int32)
y = paged_mqa_logits((q, sf), cache, w, lengths, table, ids, impl="auto")
assert y.shape == (4, 256)
```
