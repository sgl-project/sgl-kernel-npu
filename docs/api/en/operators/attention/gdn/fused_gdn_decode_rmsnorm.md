# fused_gdn_decode_rmsnorm

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `tilelang` | Unsupported | Supported |
| `triton` | Supported | Supported |
| `torch_native` | Supported | Supported |
| `ascendc` | Not implemented | Not implemented |

## Signature

The default option is `auto`, which selects `tilelang` on `Generation.ARCH35` when TileLang-Ascend is available (unless disabled via `SGL_NPU_DISABLE_TILELANG=1` or `SGL_NPU_DISABLE_FUSED_GDN_DECODE_TILELANG=1`) and falls back transparently to the 3-kernel `triton` path.

```python
from sgl_kernel_npu.operators.attention.gdn import fused_gdn_decode_rmsnorm


def fused_gdn_decode_rmsnorm(
    projected_states_qkvz,
    projected_states_ba,
    conv_weights_t,
    conv_state,
    ssm_state,
    cache_indices,
    A_log,
    dt_bias,
    norm_weight=None,
    num_k_heads=...,
    num_v_heads=...,
    scale=None,
    norm_eps=1e-6,
    activation="silu",
    conv_bias=None,
    *,
    impl="auto",
): ...
```

## Description

Fuses single-token Gated DeltaNet decode on Ascend 950 (`arch35`) into a single 56-AIV kernel:
1. Depthwise causal Conv1D (`kernel_size=4`, optional `conv_bias`, SiLU) with in-place 3-DMA `conv_state` window shift (`win_len >= 3`).
2. Row-wise `Q/K` L2 normalization (with `scale`) and GDN gating (`decay`, `beta`).
3. Recurrent Gated Delta Rule state update in place on BF16 or FP32 `ssm_state` (`[NS, NV, 128, 128]`).
4. Optional fused gated RMSNorm output (`norm_weight != None`): `RMSNorm(o, norm_weight, norm_eps) * gate(z)` (`silu`, `swish`, or `sigmoid`), or raw `[B, NV * 128]` output when `norm_weight=None`.

Padded rows (`cache_indices[b] < 0`) leave `conv_state` and `ssm_state` untouched and deterministically write zeros to `out[b]`.

## Parameters and return value

| Parameter | Type | Shape | Dtype | Default | Description and constraints |
| --- | --- | --- | --- | --- | --- |
| `projected_states_qkvz` | `torch.Tensor` | `[B, (2*NK + 2*NV)*128]` (or `[(2*NK+NV)*128]` when `norm_weight=None`) | `torch.bfloat16` | Required | Contiguous packed `[Q \| K \| V \| Z]` (or `[Q \| K \| V]`) projection output. |
| `projected_states_ba` | `torch.Tensor` | `[B, 2*NV]` | `torch.bfloat16` | Required | Contiguous packed `[b \| a]` gating projection output. |
| `conv_weights_t` | `torch.Tensor` | `[4, (2*NK + NV)*128]` | `torch.bfloat16` | Required | Contiguous transposed depthwise Conv1D weights. |
| `conv_state` | `torch.Tensor` | `[NS, >=3, (2*NK + NV)*128]` | `torch.bfloat16` | Required | Contiguous Conv1D state pool updated in place (operates on trailing 3 rows). |
| `ssm_state` | `torch.Tensor` | `[NS, NV, 128, 128]` | `torch.bfloat16`, `torch.float32` | Required | Contiguous recurrent SSM state pool updated in place. |
| `cache_indices` | `torch.Tensor` | `[B]` | `torch.int32`, `torch.int64` | Required | Active slot index per request (`< 0` skips state update and zeroes output). |
| `A_log` | `torch.Tensor` | `[NV]` | `torch.bfloat16`, `torch.float32` | Required | Contiguous per-head log-decay parameter. |
| `dt_bias` | `torch.Tensor` | `[NV]` | `torch.bfloat16`, `torch.float32` | Required | Contiguous per-head decay bias parameter. |
| `norm_weight` | `torch.Tensor` or `None` | `[128]` | `torch.bfloat16`, `torch.float32` | Required | Optional contiguous RMSNorm weight vector (`None` skips gated RMSNorm). |
| `num_k_heads` | `int` | — | — | Required | Number of Q/K heads (`1 <= NV // NK <= 8`). |
| `num_v_heads` | `int` | — | — | Required | Number of V heads (divisible by `num_k_heads`). |
| `scale` | `float` or `None` | — | — | `None` | Query scaling factor (defaults to `128 ** -0.5`). |
| `norm_eps` | `float` | — | — | `1e-6` | RMSNorm epsilon. |
| `activation` | `str` | — | — | `"silu"` | Output gate activation: `"silu"`, `"swish"`, or `"sigmoid"`. |
| `conv_bias` | `torch.Tensor` or `None` | `[(2*NK + NV)*128]` | `torch.bfloat16`, `torch.float32` | `None` | Optional depthwise Conv1D bias vector. |
| `impl` | `str` | — | — | `"auto"` | Keyword-only; `"auto"`, `"tilelang"` (`ARCH35`), `"triton"`, or `"torch_native"`. |

| Return value | Type | Shape | Dtype | Description and constraints |
| --- | --- | --- | --- | --- |
| `out` | `torch.Tensor` | `[B, NV * 128]` | `torch.bfloat16` | Contiguous gated RMSNorm output (`0` for padded slots). |

## tilelang backend

- Registered for `Generation.ARCH35` (Ascend 950). Launches 56 AIVs with a continuous 2-stage software pipeline across all `(iters * G)` heads, alias-free `SSMState_in`/`SSMState_out` streaming (`NOTALLOC_KEEP`/`NOTALLOC_CI`), `NORMAL_FV` L2 stores for `ConvState` and `Out`, hardware SFU division, and 2-row algebraic latency hiding inside `SimdVF`.

## triton backend

- 3-kernel fallback chaining `fused_conv1d_decode_gating`, `recurrent_gated_delta_rule`, and `fused_rmsnorm_gated_strided_z` (or PyTorch sigmoid RMSNorm when `activation="sigmoid"`).

## torch_native backend

- Independent FP32 PyTorch reference implementation updating `conv_state` and `ssm_state` in place.
