# fused_flash_mla_prefill

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| flash_mla | Unsupported | Verified |
| torch_native | Tested (3/4 passed) | Verified |

## Signature

```python
from sgl_kernel_npu.operators.attention import fused_flash_mla_prefill

fused_flash_mla_prefill(q, kv, indices, positions, cos_sin_cache, *, softmax_scale, sinks=None, topk_length=None, dead_rows=None, enable_q_norm=False, rms_norm_eps=0.0, n_wv_group=8, impl="auto")
```

## Description

Apply optional per-head Q RMS normalization, interleaved RoPE to the last 64 query channels, and sparse attention with the gathered BF16 KV buffer. Each selected row supplies both K and V. An attention sink adds an extra logit with a zero value. Apply inverse RoPE to the output and group the heads for output projection. For each 32 channels the quantization scale is `2^ceil(log2(max(amax, 1e-4)/448))`. Divide the result by the scale and round to E4M3. Return both the quantized output and packed scales. Both outputs are zero for empty attention rows and rows marked by `dead_rows`.

## Parameters

Tensor inputs must be on the same device. Use finite values for Q and KV.

| Parameter | Type and shape | Constraints |
| --- | --- | --- |
| q | BF16 [T,H,512] | Raw Q, T > 0, H = 64 or 128, contiguous within each token |
| kv | BF16 [S,1,512] | Gathered shared K/V with RoPE already applied, contiguous with row stride 512, S > 0 |
| indices | int32 [T,K] / [T,1,K] | Row IDs into kv. K > 0. IDs outside [0,S) are masked. K is padded to a multiple of 64 with -1 |
| positions | int32 / int64 [T] / [T,1] | Position IDs in [0,L) |
| cos_sin_cache | FP32 [L,64] | Contiguous, 32 cosines followed by 32 sines |
| softmax_scale | float | Multiplier on QK logits |
| sinks | FP32 [H] | Optional contiguous per-head sink logits, default None |
| topk_length | int32 [T] / [T,1] | Optional valid prefix length in [0,K]. Default None considers all columns, including scattered masked IDs |
| dead_rows | bool [T] / [T,1] | Optional mask to zero both outputs when True, default None |
| enable_q_norm, rms_norm_eps | bool, float | Defaults False and 0.0. Set positive epsilon when enabling norm |
| n_wv_group | int | G divides H, default 8 |
| impl | str | `auto` → `flash_mla`, `flash_mla`, `torch_native` |

## Return value

| Output | Type and shape | Meaning |
| --- | --- | --- |
| out_fp8 | E4M3 [T,G,H*512/G] | Contiguous grouped attention output in natural head order |
| out_sf | int16 [T,G,H*8/G] | MN-major scales, two UE8M0 exponent bytes per word, token stride 1 with 32-byte aligned token pitch |

## flash_mla

On first use, this implementation loads `flash_mla.fused_norm_rope_attn_rope_cast.prefill` from the external FlashMLA package. The operator reads its inputs and allocates both outputs.

For CANN 9.3.0 P250, download and install `flash_mla` version `1.0.0+d2b6d3f` from the [1229-kernel-ci wheels directory](https://github.com/vstone-w/sglang-cann93-p250-wheels/tree/1229-kernel-ci/wheels). This wheel was built from [FlashMLA commit `d2b6d3f`](https://github.com/vstone-w/FlashMLA/commit/d2b6d3f56a2d1ce2749945600aba1a618bedfe02). Select the `aarch64` or `x86_64` subdirectory for the host CPU. Both 28-core and 32-core Ascend 950 devices use the same wheel for a given host architecture.

## torch_native

An independent reference computes on CPU and transfers the outputs to the input device for accuracy validation.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.attention import fused_flash_mla_prefill

q = torch.ones(2, 64, 512, dtype=torch.bfloat16, device="npu")
kv = torch.ones(128, 1, 512, dtype=torch.bfloat16, device="npu")
ids = torch.arange(128, dtype=torch.int32, device="npu").repeat(2, 1)
pos = torch.zeros(2, dtype=torch.int32, device="npu")
table = torch.zeros(1, 64, dtype=torch.float32, device="npu")
table[:, :32] = 1
out, sf = fused_flash_mla_prefill(
    q, kv, ids, pos, table, softmax_scale=512**-0.5
)
```
