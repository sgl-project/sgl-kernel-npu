# mqa_logits

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `deep_gemm` | Unsupported | Supported |
| `torch_native` | Unsupported | Supported |

## Signature

```python
from sgl_kernel_npu.operators.indexer import mqa_logits

def mqa_logits(q, kv, weights, starts, ends, block_indices=None, block_size=16, *, impl="auto"): ...
```

`auto` selects `deep_gemm` on arch35.

## Description

For each selected key j, compute `sum_h weights[h] * relu(dot(q[h], kv[j]))`. Each rectified dot product and each successive head accumulation round to BF16. Rows are compact. Only read the leading scores for selected keys.

A pair contains data and scales. Store E4M3FN as FP8 or pack two E2M1 values per int8, low nibble first. Each group of 32 channels shares one UE8M0 byte (multiply by `2**(byte-127)`). View adjacent bytes as int16, giving a scale shape with the same leading dimensions and final dimension D/64.

## Parameters

Pass contiguous tensors on the same NPU.

| Name | Type | Description |
| --- | --- | --- |
| `q` | pair | Logical `[T,H,D]`, D = 64 or 128. H is a multiple of 4 in 4–64. Sparse mode requires D = 128 and H ≤ 32. |
| `kv` | pair | Logical `[L,D]` keys in the same format as q. |
| `weights` | BF16 Tensor | `[T,H]` head weights. |
| `starts, ends` | int32 Tensors | `[T]` each. Supply `0 ≤ start ≤ end ≤ L` per row. The end is exclusive. |
| `block_indices` | int32 Tensor / None | Default `None` selects all keys in range. Otherwise `[T,C]`, 1 ≤ C ≤ 4096. With B = block_size, the first `min(C, ceil((end-start)/B))` IDs must increase strictly. ID i starts at `i*B + start%B`, within the range. Clip the last block at end. |
| `block_size` | int | 8 or 16, default 16. Used only for sparse rows. |
| `impl` | str | `"auto"` (default), `"deep_gemm"` or `"torch_native"`. |

## Returns

| Name | Description |
| --- | --- |
| `output` | BF16 `[T,L]` or `[T,C*B]` in block order. Unused columns are undefined. Row stride may include padding. |

## deep_gemm

Build and install [sgl-deepgemm-ascend](../../../../../python/deep_gemm/operators.md) from this repository. The backend loads it on first use and calls `fp8_fp4_mqa_logits` or `fp8_fp4_sparse_mqa_logits`.

## torch_native

The reference computes on CPU and returns the result on the input NPU. Select it explicitly for correctness checks.

## Example

```python
import torch
from sgl_kernel_npu.operators.indexer import mqa_logits

def mx(shape):
    data = torch.randn(shape).to(torch.float8_e4m3fn).npu()
    scales = torch.full((*shape[:-1], 4), 127, dtype=torch.uint8)
    return data, scales.view(torch.int16).npu()

q, kv = mx((128, 8, 128)), mx((4096, 128))
w = torch.ones(128, 8, dtype=torch.bfloat16, device="npu")
start = torch.zeros(128, device="npu", dtype=torch.int32)
end = torch.full_like(start, 4096)
y = mqa_logits(q, kv, w, start, end, impl="auto")
blocks = torch.arange(0, 256, 2, device="npu", dtype=torch.int32).repeat(128, 1)
z = mqa_logits(q, kv, w, start, end, blocks, 16)
assert y.shape == (128, 4096) and z.shape == (128, 2048)
```
