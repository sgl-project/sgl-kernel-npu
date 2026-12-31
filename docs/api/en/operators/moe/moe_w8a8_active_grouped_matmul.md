# moe_w8a8_active_grouped_matmul

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `ascendc` | Supported | Unsupported |
| `torch_native` | Supported | Unsupported |

## Signature

`auto` selects `ascendc`.

```python
from sgl_kernel_npu.operators.moe import moe_w8a8_active_grouped_matmul


def moe_w8a8_active_grouped_matmul(
    x,
    x_scale,
    w13_weight,
    w13_scale,
    w2_weight,
    w2_scale,
    group_list,
    group_list_type=1,
    full_row_min_tiles=0,
    block_dim=0,
    *,
    impl="auto",
): ...
```

## Description

Computes a two-stage W8A8 Mixture-of-Experts (MoE) MLP layer over permuted token activations while skipping empty experts on device without host synchronization.

For each expert $e \in [0, E)$ with positive token count $c_e > 0$ occupying contiguous rows $X_e \in \mathbb{Z}_8^{c_e \times K}$:

1. **Gate/Up projection and dequantization**:
   $$G_e, U_e = \text{split}\!\left(\text{float32}(X_e W_{13,e}) \odot (\text{x\_scale}_e \cdot \text{w13\_scale}_e)\right), \quad G_e, U_e \in \mathbb{R}^{c_e \times K_2}$$
2. **SwiGLU and per-token symmetric dynamic INT8 quantization**:
   $$H_e = (G_e \odot \sigma(G_e)) \odot U_e, \quad s_e = \frac{\max_j |H_{e,\cdot,j}|}{127}, \quad \hat{H}_e = \text{round\_to\_int8}(H_e / s_e)$$
3. **Down projection and BF16 dequantization**:
   $$Y_e = \text{bfloat16}\!\left(\text{float32}(\hat{H}_e W_{2,e}) \odot (s_e \cdot \text{w2\_scale}_e)\right) \in \mathbb{BF16}^{c_e \times N_2}$$

Any trailing rows beyond $\sum_e c_e$ (for example, padded graph buffers) are filled with zeros.

## Parameters and return value

All tensors must reside on the same NPU device and be contiguous in their logical or packed layout.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `x` | Tensor | Required | INT8 `[M, K]` permuted token activations (`0 <= M <= 65535`, `K` multiple of 64 in `[64, 7168]`). |
| `x_scale` | Tensor | Required | FP32 `[M]` or `[M, 1]` per-token input quantization scales. |
| `w13_weight` | Tensor | Required | INT8 `[E, K, 2 * K2]` in `FRACTAL_NZ` format or 5-D packed `zN` `[E, (2 * K2) // 32, K // 16, 16, 32]`, with `K2` in `{128, 160, 256, 320, 512, 640, 768, 1024}`. |
| `w13_scale` | Tensor | Required | FP32 `[E, 2 * K2]` per-channel gate/up weight scales. |
| `w2_weight` | Tensor | Required | INT8 `[E, K2, N2]` in `FRACTAL_NZ` format or 5-D packed `zN` `[E, N2 // 32, K2 // 16, 16, 32]`, with `N2` a multiple of 512 in `[512, 7168]`. |
| `w2_scale` | Tensor | Required | FP32 `[E, N2]` per-channel down-projection weight scales. |
| `group_list` | Tensor | Required | INT32 or INT64 `[E]` per-expert token counts or cumulative sums (`1 <= E <= 1024`, `E + ceil(M / 16) <= 2048`). |
| `group_list_type` | int | `1` | `1` when `group_list` stores per-expert counts; `0` when it stores cumulative sums. |
| `full_row_min_tiles` | int | `0` | Tail-wave tile threshold for splitting W2 output columns across Cube cores. `0` selects `(aic_cores * 2) // 3`. |
| `block_dim` | int | `0` | AI Cube core count for the W13 and W2 stages. `0` uses all available Cube cores. |
| `impl` | str | `"auto"` | Implementation to use (`"auto"`, `"ascendc"`, or `"torch_native"`). |

| Return | Type | Description |
| --- | --- | --- |
| `out` | Tensor | BF16 `[M, N2]` expert MLP outputs. |

## ascendc backend

- Scans `group_list` on device to build a compact active-tile descriptor table, completely skipping inactive experts without D2H synchronization (NPU graph capture compatible).
- Uses double-buffered Cube/Vector ping-pong execution for both W13 + SwiGLU + dynamic INT8 quantization and streaming W2 + BF16 dequantization across 20-AIC and 24-AIC `arch22` targets.

## torch_native backend

- Unpacks `FRACTAL_NZ` or 5-D `zN` weights to `[E, K, N]` and evaluates exact `INT32` grouped GEMMs, FP32 SwiGLU, dynamic symmetric INT8 quantization, and BF16 down-projection dequantization per active expert.

## Example

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.moe import moe_w8a8_active_grouped_matmul

m, k, k2, n2, experts = 12, 2048, 512, 2048, 128
x = torch.randint(-32, 32, (m, k), dtype=torch.int8, device="npu")
x_scale = torch.full((m,), 0.02, dtype=torch.float32, device="npu")
w13 = torch_npu.npu_format_cast(
    torch.randint(-32, 32, (experts, k, 2 * k2), dtype=torch.int8, device="npu"), 29
)
w13_scale = torch.full((experts, 2 * k2), 0.01, dtype=torch.float32, device="npu")
w2 = torch_npu.npu_format_cast(
    torch.randint(-32, 32, (experts, k2, n2), dtype=torch.int8, device="npu"), 29
)
w2_scale = torch.full((experts, n2), 0.01, dtype=torch.float32, device="npu")
group_list = torch.zeros(experts, dtype=torch.int64, device="npu")
group_list[3] = 7
group_list[41] = 5

out = moe_w8a8_active_grouped_matmul(
    x, x_scale, w13, w13_scale, w2, w2_scale, group_list, group_list_type=1, impl="ascendc"
)
```
