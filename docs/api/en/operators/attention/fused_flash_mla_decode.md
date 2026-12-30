# fused_flash_mla_decode

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| flash_mla | Unsupported | Supported |
| torch_native | Supported | Supported |

## Signature

```python
from sgl_kernel_npu.operators.attention import fused_flash_mla_decode

fused_flash_mla_decode(q, k_cache, indices, topk_length, positions, cos_sin_cache, *, softmax_scale, sinks=None, extra_k_cache=None, extra_indices=None, extra_topk_length=None, live_rows=None, enable_q_norm=False, rms_norm_eps=0.0, n_wv_group=8, impl='auto')
```

## Description

Let $T$ be the number of query rows, $H$ the heads per row, and $G$ the number of output groups, each containing $H/G$ consecutive heads. $K$ and $K_{extra}$ are the index widths of the main and extra pools, and $L$ is the number of rows in the rotary table. For row $t$ and head $h$, let $p=\text{positions}[t]$ with $0\le p<L$. The following equations describe one head.

**Query normalization and rotation.** With `enable_q_norm=True`, use $\epsilon=$ `rms_norm_eps` to compute the reciprocal RMS of the raw query $q$. Otherwise set $r=1$. The fused kernel applies $r$ to the attention logits.

$$
r=\left(\frac{1}{512}\sum_{i=0}^{511}q_i^2+\epsilon\right)^{-1/2}.
$$

The rotation $R_p$ preserves the first 448 channels. For each adjacent pair $(a,b)=(x_{448+2j},x_{449+2j})$ in the last 64 channels, $0\le j<32$, read $c_j,s_j$ from columns $j$ and $32+j$ of row $p$ in `cos_sin_cache`.

$$
R_p(a,b)=(a c_j-b s_j,\ a s_j+b c_j),\qquad
R_p^{-1}(a,b)=(a c_j+b s_j,\ b c_j-a s_j).
$$

**Sparse attention.** Let $I_t$ contain all nonnegative entries in the valid prefixes of both pools, counting duplicates. Each unpacked row $v_i$ serves as both key and value. Let $s=$ `softmax_scale`. When present, the sink contributes the logit `sinks[h]` with a zero value vector, so its contribution $B_h$ appears only in the denominator.

$$
\ell_i=s\,r\,\langle\operatorname{BF16}(R_p(q)),v_i\rangle,\qquad
B_h=\begin{cases}\exp(\mathrm{sinks}[h]) & \text{with sinks},\\0 & \text{otherwise}.\end{cases}
$$

$$
y_{t,h}=R_p^{-1}\left(\frac{\sum_{i\in I_t}\exp(\ell_i)v_i}
{\sum_{i\in I_t}\exp(\ell_i)+B_h}\right).
$$

**Grouped quantization.** Concatenate heads within each group and split the result into blocks $x$ of 32 consecutive channels. Compute one exponent $e$ per block and emit E4M3 data and a UE8M0 scale byte. Pack each consecutive pair of scale bytes into one int16 in order.

$$
e=\left\lceil\log_2\frac{\max(\max_i |x_i|,10^{-4})}{448}\right\rceil,\qquad
u_i=\operatorname{E4M3}\left(\operatorname{clip}(x_i/2^e,-448,448)\right),\qquad
\mathrm{sf}=e+127.
$$

If $I_t$ is empty or `live_rows[t]=False`, zero both the FP8 payload and packed scales for that row, even when sinks are present.

## Parameters

Use contiguous tensors on the same NPU.

| Parameter | Type and shape | Constraints |
| --- | --- | --- |
| q | BF16 [T,H,512] | Raw Q, T > 0, H = 64 or 128, contiguous within each token |
| k_cache | uint8 / int8 / E4M3 [P,B,1,528] | B > 1. 512 E4M3 bytes followed by 16 UE8M0 scales |
| indices | int32 [T,K] / [T,1,K] | Physical row IDs or -1 holes. K > 0. Automatically padded to a multiple of 64 with -1 |
| topk_length | int32 [T] / [T,1] | Valid prefix length in [0,K] |
| positions | int32 / int64 [T] / [T,1] | Position IDs in [0,L) |
| cos_sin_cache | FP32 [L,64] | 32 cosines followed by 32 sines |
| softmax_scale | float | Multiplier on QK logits |
| sinks | FP32 [H] | Optional per-head logits, default None |
| extra_k_cache | uint8 / int8 / E4M3 [P2,B2,1,528 or 288] | Default None. B2 > 1. 288-byte rows use 256 E2M1 bytes (low nibble first) and 32 E4M3 scales |
| extra_indices, extra_topk_length | int32 | Default None. Same rules as the first pool with independent K. Supply all three extra arguments together |
| live_rows | bool [T] / [T,1] | False clears both outputs for that row. Default None |
| enable_q_norm, rms_norm_eps | bool, float | False and 0.0. Set positive epsilon when enabling norm |
| n_wv_group | int | G divides H, default 8 |
| impl | str | `auto` → `flash_mla`, `flash_mla`, `torch_native` |

## Return value

| Output | Type and shape | Meaning |
| --- | --- | --- |
| out_fp8 | E4M3 [T,G,H*512/G] | Grouped output |
| out_sf | int16 [T,G,H*8/G] | MN-major, two UE8M0 bytes per word, token stride 1 |

## flash_mla

On first use, this implementation loads `flash_mla.fused_norm_rope_attn_rope_cast.decode` from the external FlashMLA package. Pass in-range physical rows and positions. The operator reads its inputs and allocates both outputs.

For CANN 9.3.0 P250, download and install `flash_mla` version `1.0.0+d2b6d3f` from the [1229-kernel-ci wheels directory](https://github.com/vstone-w/sglang-cann93-p250-wheels/tree/1229-kernel-ci/wheels). This wheel was built from [FlashMLA commit `d2b6d3f`](https://github.com/vstone-w/FlashMLA/commit/d2b6d3f56a2d1ce2749945600aba1a618bedfe02). Select the `aarch64` or `x86_64` subdirectory for the host CPU. Both 28-core and 32-core Ascend 950 devices use the same wheel for a given host architecture.

## torch_native

The independent CPU reference transfers results back to the input device. Use it for correctness checks.

The reference clears invalid gathered rows before unpacking. For FP8 KV, a scale byte of 0 gives zero and bytes above 224 use the scale for 224, matching the Ascend kernel.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.attention import fused_flash_mla_decode

q = torch.ones(1, 64, 512, dtype=torch.bfloat16, device="npu")
kv = torch.full((1, 128, 1, 528), 127, dtype=torch.uint8, device="npu")
kv[..., :512] = 56  # E4M3 1.0
pos = torch.zeros(1, device="npu", dtype=torch.int32)
ids = torch.arange(128, device="npu", dtype=torch.int32)[None]
table = torch.zeros(1, 64, device="npu")
table[:, :32] = 1
out, sf = fused_flash_mla_decode(
    q, kv, ids, pos + 128, pos, table, softmax_scale=512**-0.5, impl="auto"
)
```
