# fused_gdn_verify_rmsnorm

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `tilelang` | Unsupported | Supported |
| `triton` | Unsupported | Supported |
| `torch_native` | Supported | Supported |
| `ascendc` | Not implemented | Not implemented |

## Signature

The default option is `auto`, which selects `tilelang` on `Generation.ARCH35` when TileLang-Ascend is available (`1 <= k_ver <= 16`, `1 <= NV // NK <= 8`, BF16/FP32 `ssm_states`, optional `conv_bias`, optional `norm_weight`; disable via `SGL_NPU_DISABLE_TILELANG=1` or `SGL_NPU_DISABLE_FUSED_GDN_VERIFY_TILELANG=1`), falling back transparently to the 2-kernel `triton` (or `torch_native`) path.

```python
from sgl_kernel_npu.operators.attention.gdn import fused_gdn_verify_rmsnorm


def fused_gdn_verify_rmsnorm(
    qkvz,
    ba,
    conv_weights_t,
    conv_states,
    A_log,
    dt_bias,
    ssm_states,
    cache_indices,
    norm_weight,
    *,
    batch_size,
    k_ver,
    num_k_heads,
    num_v_heads,
    head_dim=128,
    scale=None,
    eps=1e-6,
    norm_eps=1e-6,
    activation="silu",
    query_start_loc=None,
    workspace=None,
    linear_layer_idx=0,
    conv_bias=None,
    impl="auto",
): ...
```

## Description

Fuses the full speculative verification Gated DeltaNet block (`1 <= k_ver <= 16`, `1 <= G = NV // NK <= 8`) into a single Ascend 950 (`arch35`) MixedKernel (28 AIC + 56 AIV) with a 3-stage cross-core software pipeline (using a specialized packed fast path for `2 <= k_ver <= 4, 1 <= G <= 4, (G+1)*k_ver <= 16`, BF16 `ssm_states`, no `conv_bias`, `norm_weight != None`, and a generalized O(1)-UB-in-G kernel covering all remaining configurations):
1. Depthwise causal Conv1D (`kernel_size=4`, optional `conv_bias`, SiLU) across `k_ver` tokens with in-place 3-DMA `conv_states` window shift.
2. Row-wise `Q/K` L2 normalization, cumulative log-decay (`rec_g`), and `beta = sigmoid(b)`.
3. Batched `vexp` and WY inverse `T = (I + L)^{-1}` (register-only SSA for small `k_ver`, UB-backed for `k_ver <= 16`).
4. Pipelined 28-AIC Cube GEMM streaming read-only BF16 or FP32 `ssm_states` (`NOTALLOC_KEEP`) with per-block exact iteration counts.
5. Register-resident `vnew`, hardware SFU division, and optional fused gated RMSNorm output (`silu`, `swish`, `sigmoid`, or raw output when `norm_weight=None`).
6. Compact verify commit records `(rec_k, rec_v, rec_g)` written directly into `workspace` (or fresh tensors) with `NORMAL_FV` L2 store policy.

## Parameters and return value

| Parameter | Type | Shape | Dtype | Default | Description and constraints |
| --- | --- | --- | --- | --- | --- |
| `qkvz` | `torch.Tensor` | `[>= B * k_ver, (2*NK + 2*NV)*128]` (or `(2*NK+NV)*128` when `norm_weight=None`) | `torch.bfloat16` | Required | Contiguous packed `[Q \| K \| V \| Z]` (or `[Q \| K \| V]`) projection output. |
| `ba` | `torch.Tensor` | `[>= B * k_ver, 2 * NV]` | `torch.bfloat16` | Required | Contiguous packed `[b \| a]` gating projection output. |
| `conv_weights_t` | `torch.Tensor` | `[4, (2*NK + NV)*128]` | `torch.bfloat16` | Required | Contiguous transposed depthwise Conv1D weights. |
| `conv_states` | `torch.Tensor` | `[NS, k_ver + 2, (2*NK + NV)*128]` | `torch.bfloat16` | Required | Contiguous Conv1D state pool updated in place for valid slots. |
| `A_log` | `torch.Tensor` | `[NV]` | `torch.bfloat16`, `torch.float32` | Required | Contiguous per-head log-decay parameter. |
| `dt_bias` | `torch.Tensor` | `[NV]` | `torch.bfloat16`, `torch.float32` | Required | Contiguous per-head decay bias parameter. |
| `ssm_states` | `torch.Tensor` | `[NS, NV, 128, 128]` | `torch.bfloat16`, `torch.float32` | Required | Contiguous read-only SSM state pool. |
| `cache_indices` | `torch.Tensor` | `[>= B]` | `torch.int32`, `torch.int64` | Required | Active slot index per request (`< 0` skips state writes and zeroes output). |
| `norm_weight` | `torch.Tensor` or `None` | `[128]` | `torch.bfloat16`, `torch.float32` | Required | Optional contiguous RMSNorm weight vector (`None` skips gated RMSNorm). |
| `batch_size` | `int` | — | — | Required | Number of requests `B`. |
| `k_ver` | `int` | — | — | Required | Verification width (`1 <= k_ver <= 16` for `tilelang`; `2 <= k_ver <= 16` for `triton`). |
| `num_k_heads` | `int` | — | — | Required | Number of Q/K heads (`1 <= NV // NK <= 8` for `tilelang`). |
| `num_v_heads` | `int` | — | — | Required | Number of V heads (divisible by `num_k_heads`). |
| `head_dim` | `int` | — | — | `128` | Per-head dimension (`128` only). |
| `scale` | `float` or `None` | — | — | `None` | Query scaling factor (defaults to `128 ** -0.5`). |
| `eps` | `float` | — | — | `1e-6` | Q/K L2Norm epsilon. |
| `norm_eps` | `float` | — | — | `1e-6` | RMSNorm epsilon. |
| `activation` | `str` | — | — | `"silu"` | Output gate activation: `"silu"`, `"swish"`, or `"sigmoid"`. |
| `query_start_loc` | `torch.Tensor` or `None` | `[>= B + 1]` | `torch.int32`, `torch.int64` | `None` | Optional cumulative token offsets; empty rows (`qsl[b+1] <= qsl[b]`) skip `conv_states` mutation and zero output. |
| `workspace` | `FusedGDNVerifyWorkspace` or `None` | — | — | `None` | Optional static multi-layer workspace populated at `linear_layer_idx`. |
| `linear_layer_idx` | `int` | — | — | `0` | Layer index into `workspace`. |
| `conv_bias` | `torch.Tensor` or `None` | `[(2*NK + NV)*128]` | `torch.bfloat16`, `torch.float32` | `None` | Optional depthwise Conv1D bias vector. |
| `impl` | `str` | — | — | `"auto"` | Keyword-only; `"auto"`, `"tilelang"` (`ARCH35`), `"triton"` (`ARCH35`), or `"torch_native"`. |

| Return value | Type | Shape | Dtype | Description and constraints |
| --- | --- | --- | --- | --- |
| `out` | `torch.Tensor` | `[B * k_ver, NV * 128]` | `torch.bfloat16` | Contiguous gated RMSNorm verify output (`0` for padded/empty slots). |
| `rec_k` | `torch.Tensor` | `[B, k_ver, NK, 128]` | `torch.bfloat16` | Normalized key commit record. |
| `rec_v` | `torch.Tensor` | `[B, k_ver, NV, 128]` | `torch.bfloat16` | WY innovation commit record. |
| `rec_g` | `torch.Tensor` | `[B, k_ver, NV]` | `torch.float32` | Cumulative log-decay commit record. |

## tilelang backend

- Registered for `Generation.ARCH35` (Ascend 950). Single 28-AIC + 56-AIV MixedKernel with 3-stage cross-core pipelining, per-block exact iteration counts, register-resident `vnew`, hardware SFU division, and `NORMAL_FV` L2 store policy for `ConvState`, `Out`, `RecK`, `RecV`, and `RecG`.

## triton backend

- 2-kernel fallback chaining `fused_conv1d_gdn_verify` and `fused_rmsnorm_gated_strided_z` (or PyTorch sigmoid RMSNorm when `activation="sigmoid"`).

## torch_native backend

- Independent FP32 PyTorch reference implementation matching sequential single-token GDN decode + gated RMSNorm.
