# fused_linear_replayssm_decode

## Hardware support

| Implementation | arch 2201 | arch 3510 |
| --- | --- | --- |
| `ascendc` | Supported | Supported |
| `triton` | Supported | Supported |
| `torch_native` | Supported | Supported |

`auto` selects `ascendc` on arch 2201 and arch 3510 when the input dtypes, shapes, strides, and cache length satisfy the Ascend C constraints (falling back to `triton` otherwise).

## Signature

```python
from sgl_kernel_npu.operators.attention import fused_linear_replayssm_decode

def fused_linear_replayssm_decode(
    mixed_qkv,
    a,
    b,
    A_log,
    dt_bias,
    scale,
    initial_state,
    d_cache,
    k_cache,
    g_cache,
    out,
    ssm_state_indices,
    write_pos,
    force_flush=None,
    use_qk_l2norm_in_kernel=False,
    is_kda=False,
    lower_bound=None,
    *,
    impl="auto",
):
    ...
```

## Description

Buffered output-only linear-attention autoregressive decode (`T = 1` token per sequence) for ReplaySSM Part A. Supports both scalar-gate Gated DeltaNet (`is_kda=False`) and per-K-channel Kimi Delta Attention (`is_kda=True`) with a per-slot ring buffer of length `L`.

For each valid row with physical state slot `s = ssm_state_indices[n] >= 0` and ring cursor `m = write_pos[n]`, using Q/K head `h = hv // (HV // H)` and optional L2 normalization:

```text
q = scale * q_raw / sqrt(sum(q_raw^2) + 1e-6)   # if use_qk_l2norm_in_kernel
k = k_raw / sqrt(sum(k_raw^2) + 1e-6)           # if use_qk_l2norm_in_kernel
beta = float(cast_to_b_dtype(sigmoid(b)))
g_cur = -exp(A_log) * softplus(a + dt_bias, beta=1, threshold=20)
        # KDA with lower_bound != None: lower_bound * sigmoid(exp(A_log) * (a + dt_bias))
alpha_cur = exp(g_cur)
```

With committed ring entries `j = 0 .. min(m, L) - 1`:

```text
A = exp(sum_j g_j)
W_j = exp(sum_{i>j} g_i)
S = S_0 * diag(A * alpha_cur) + sum_j d_j (W_j * alpha_cur * k_j)^T
d_cur = beta * (v - S @ k)
out = S @ q + d_cur * (k^T q)
```

- When `m >= L - 1` or `force_flush[n] != 0` (flush step), folds the ring and current token back into `initial_state[s]` in place: `S_new = S + d_cur k^T`.
- Otherwise (non-flush step), leaves `initial_state[s]` untouched and appends `(d_cur, k, g_cur)` at ring position `m` (when `0 <= m < L`).
- Rows with `ssm_state_indices[n] < 0` write zeros to `out[n, 0]` without mutating state or ring buffers.

## Parameters and return value

| Parameter | Type | Shape | Dtype | Default | Description and constraints |
| --- | --- | --- | --- | --- | --- |
| `mixed_qkv` | `torch.Tensor` | `[B, 2*H*K + HV*V]` | `bfloat16` (`ascendc`); floating point (`triton`, `torch_native`) | Required | Packed Q, K, V after conv1d. |
| `a` | `torch.Tensor` | `[B, HV]` (GDN) or `[B, HV, K]` / `[B, HV*K]` (KDA) | Same as `mixed_qkv` | Required | Gate input. |
| `b` | `torch.Tensor` | `[B, HV]` | Same as `mixed_qkv` | Required | Pre-sigmoid beta logits. |
| `A_log` | `torch.Tensor` | `[HV]` | `float32` | Required | Per-value-head log decay scale. |
| `dt_bias` | `torch.Tensor` | `[HV]` (GDN) or `[HV, K]` / `[HV*K]` (KDA) | `float32` or `bfloat16` (`ascendc`); floating point (`triton`, `torch_native`) | Required | Gate bias. |
| `scale` | `float` | — | — | Required | Query scale factor. |
| `initial_state` | `torch.Tensor` | `[num_slots, HV, V, K]` | `float32` or `bfloat16` | Required | Checkpoint state pool updated in place on flush; inner 3 dims `[HV, V, K]` must be contiguous. |
| `d_cache` | `torch.Tensor` | `[num_slots, HV, L, V]` | `float32` or `bfloat16` | Required | Delta ring buffer updated in place on non-flush steps. |
| `k_cache` | `torch.Tensor` | `[num_slots, H, L, K]` | Same as `d_cache` | Required | Key ring buffer updated in place on non-flush steps. |
| `g_cache` | `torch.Tensor` | `[num_slots, HV, L]` (GDN) or `[num_slots, HV, L, K]` (KDA) | `float32` | Required | Log-decay ring buffer updated in place on non-flush steps. |
| `out` | `torch.Tensor` | `[B, 1, HV, V]` | Same as `mixed_qkv` | Required | Contiguous output buffer written in place. |
| `ssm_state_indices` | `torch.Tensor` | `[B]` | `int32` (`ascendc`); `int32` or `int64` (`triton`, `torch_native`) | Required | Physical state slot per decode row. |
| `write_pos` | `torch.Tensor` | `[B]` | `int32` | Required | Per-row ring write cursor. |
| `force_flush` | `torch.Tensor` or `None` | `[B]` | `int32` | `None` | Optional per-row flush mask; non-zero forces checkpoint flush. |
| `use_qk_l2norm_in_kernel` | `bool` | — | — | `False` | Whether to L2-normalize Q and K before scaling and recurrence. |
| `is_kda` | `bool` | — | — | `False` | `False` for GDN scalar gate; `True` for KDA per-K gate. |
| `lower_bound` | `float` or `None` | — | — | `None` | Optional safe-gate lower bound; valid only when `is_kda=True`. |
| `impl` | `str` | — | — | `"auto"` | Keyword-only; `"auto"`, `"ascendc"`, `"triton"`, or `"torch_native"`. |

| Return value | Type | Shape | Dtype | Description |
| --- | --- | --- | --- | --- |
| `(out, initial_state)` | `tuple[torch.Tensor, torch.Tensor]` | `[B, 1, HV, V]`, `[num_slots, HV, V, K]` | Same as inputs | Same tensor objects mutated in place. |

## ascendc backend

- Supported on arch 2201 and arch 3510 (`SglFusedLinearReplayssmDecode`, selected by `auto` when the constraints below hold).
- Requires `mixed_qkv`, `a`, `b`, `out` in `bfloat16`; `A_log`, `g_cache` in `float32`; `dt_bias` in `float32` or `bfloat16`; `initial_state`, `d_cache`, `k_cache` in `float32` or `bfloat16` with matching `d_cache`/`k_cache` dtype (a `bfloat16` `initial_state` requires a `bfloat16` ring).
- Requires `H > 0`, `0 < HV <= 256`, `HV % H == 0`, `K in {64, 128}`, `1 <= V <= 128`, `1 <= L <= 32`, matching device/shape metadata across all inputs, contiguous in-place buffers (`d_cache`/`k_cache`/`g_cache`/`out`), and `initial_state` contiguous in its inner 3 dims `[HV, V, K]` with `stride(0) >= HV * V * K`. Read-only inputs are made contiguous automatically if needed.
- On arch 2201, large-batch BF16-state GDN (`B * HV > 2 * num_aiv`) uses an AIC/AIV hybrid Cube+Vector kernel while small-batch BF16-state GDN, FP32-state GDN, and KDA use pure-AIV Vector kernels. On arch 3510, all paths use pure-AIV Regbase kernels.

## triton backend

- Pure-Vector 1D persistent Triton kernel for Ascend NPU.
- Supports `float16`, `bfloat16`, and `float32` inputs/states/rings, arbitrary power-of-two-bounded `K` (`NK = 1`, e.g., `K = 96`), and `L > 32` via a streaming fallback loop.
- Uses a bulk 2D ring load path when `1 < L <= 32` and `BV = min(next_power_of_2(V), 64)`.

## torch_native backend

- Independent PyTorch FP32 reference implementation supporting both GDN and KDA, optional `lower_bound`, negative padding slots, and arbitrary cache lengths.

## Example

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.attention import fused_linear_replayssm_decode

B, H, HV, K, V, L = 4, 4, 8, 128, 128, 16
device, dtype = "npu", torch.bfloat16
mixed_qkv = torch.randn(B, 2 * H * K + HV * V, device=device, dtype=dtype)
a = torch.randn(B, HV, device=device, dtype=dtype) * 0.5
b = torch.randn(B, HV, device=device, dtype=dtype)
A_log = torch.randn(HV, device=device, dtype=torch.float32) * 0.2
dt_bias = torch.randn(HV, device=device, dtype=torch.float32) * 0.1
state = torch.zeros(B, HV, V, K, device=device, dtype=dtype)
d_cache = torch.zeros(B, HV, L, V, device=device, dtype=dtype)
k_cache = torch.zeros(B, H, L, K, device=device, dtype=dtype)
g_cache = torch.zeros(B, HV, L, device=device, dtype=torch.float32)
out = torch.empty(B, 1, HV, V, device=device, dtype=dtype)
indices = torch.arange(B, device=device, dtype=torch.int32)
write_pos = torch.zeros(B, device=device, dtype=torch.int32)

out, state = fused_linear_replayssm_decode(
    mixed_qkv,
    a,
    b,
    A_log,
    dt_bias,
    K**-0.5,
    state,
    d_cache,
    k_cache,
    g_cache,
    out,
    indices,
    write_pos,
    use_qk_l2norm_in_kernel=True,
    impl="auto",
)
print(out.shape)  # torch.Size([4, 1, 8, 128])
```
