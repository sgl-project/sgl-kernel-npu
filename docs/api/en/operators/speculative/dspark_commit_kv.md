# dspark_commit_kv

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| triton | Unsupported | Supported |
| torch_native | Unverified | Supported |

`auto` selects Triton on Ascend 950 (arch35). Atlas A2/A3 (arch22) lack both [dynamic MX quantization](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/920/API/aolapi/context/ops-nn/aclnnDynamicMxQuant.md) and the [MXFP8 matmul mode](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/920/API/aolapi/context/ops-nn/aclnnQuantMatmulV5.md) required by this implementation. On arch22, `auto` and `triton` raise `UnsupportedGenerationError`. The CPU reference requires explicit `impl="torch_native"`.

## Signature

```python
from sgl_kernel_npu.operators.speculative import dspark_commit_kv

dspark_commit_kv(x, weight, weight_scale, gamma, cos, sin, slots, *, caches, eps=1e-06, impl='auto')
```

## Description

Stack the three WKV matrices once before graph capture. The operator quantizes X once and runs one MXFP8 matrix multiplication. For each 512-channel stage it computes `x * rsqrt(mean(x²) + eps) * gamma`, rounds to BF16, rotates the final 64 channels and packs the first 448 in groups of 64. The E4M3 divisor is `max(2^-22, 2^ceil(log2(amax/448)))`. The ring stores 128 rotary bytes, 448 E4M3 bytes and seven BF16 scales. The last 18 bytes are preserved.

## Parameters

Use contiguous tensors on the same NPU.

| Parameter | Type and shape | Constraints |
| --- | --- | --- |
| x | BF16 [T,D] | T >= 0. D is a positive multiple of 128 |
| weight | E4M3 [1536,D] | Three consecutive 512-row matrices |
| weight_scale | uint8 / E8M0 [1536,D/64,2] | One exponent byte per 32 input channels |
| gamma | BF16 [3,512] | Stage RMSNorm weights |
| cos, sin | BF16 [T,64] or [3,T,64] | Use two shared tables or two stage-specific tables. Repeat each coefficient in adjacent pairs |
| slots | int32 / int64 [T] | Unique valid slots in [0,N). Other entries redirect to the cleared sink N |
| caches | 3 × uint8 [N+1,608] | Writable, disjoint, BF16-aligned rings. N ≥ 1. Unselected rows are preserved |
| eps | float | Positive RMSNorm epsilon, default 1e-6 |
| impl | str | `auto` → `triton`, `triton`, `torch_native` |

## Return value

| Output | Type and shape | Meaning |
| --- | --- | --- |
| effective_slots | int32 [T] | Destination rows shared by all stages. Caches are updated in place |

## triton

Requires Ascend 950, Triton-Ascend and TorchNPU with dense MXFP8 matmul. CANN supplies the projection and reciprocal RMS. The Triton kernel applies each stage’s weights, rotation, quantization and scatter. Allocate a dedicated sink in each V4 ring.

## torch_native

The independent CPU reference transfers results back to the input device. Use it for correctness checks.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.speculative import dspark_commit_kv

with torch.device("npu"):
    x = torch.ones(2, 5120, dtype=torch.bfloat16)
    w = torch.ones(1536, 5120).to(torch.float8_e4m3fn)
    scales = torch.full((1536, 80, 2), 127, dtype=torch.uint8)
    gamma = torch.ones(3, 512, dtype=torch.bfloat16)
    cos = torch.ones(2, 64, dtype=torch.bfloat16)
    slots = torch.tensor([0, -1], dtype=torch.int32)
    rings = [torch.zeros(9, 608, dtype=torch.uint8) for _ in range(3)]
    dst = dspark_commit_kv(
        x, w, scales, gamma, cos, torch.zeros_like(cos), slots, caches=rings, impl="auto"
    )
```
