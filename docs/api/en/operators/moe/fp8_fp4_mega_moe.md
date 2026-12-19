# fp8_fp4_mega_moe

## Hardware support

| impl | arch22 | arch35 |
| --- | --- | --- |
| `deep_gemm` | Unsupported | Supported |

## Signature

```python
from sgl_kernel_npu.operators.moe import fp8_fp4_mega_moe

fp8_fp4_mega_moe(
    y, l1_weights, l2_weights, sym_buffer, *,
    shared_l1_weights, shared_l2_weights,
    activation_clamp=None, shared_routed_post_scale=None,
    num_ai_cores=None, impl="auto",
)
```

## Description

`auto` selects the optional [DeepGEMM wheel](../../../../../python/deep_gemm/README.md).
The single-node EP8 kernel dispatches FP8 inputs, runs routed FP4 and shared FP8
SwiGLU experts, then combines their results on the current NPU stream.
It reads from a DeepGEMM symmetric buffer. The buffer returned by
[get_symm_buffer_for_mega_moe](get_symm_buffer_for_mega_moe.md) has a different layout.

For a finite post-scale `s`, Combine applies the routing weights in slot order.
It computes `shared + s * float32(bfloat16(sum(weight[i] * expert[i])))`,
ignoring slots with ID -1. Pass unscaled weights, or use 1.0 when the routing
step already included the scale. Omitting the post-scale keeps the provider's
original weighting order.

## Parameters

Keep all tensors contiguous on the same NPU. T is the local row count.
H (hidden size) must be a multiple of 512. I (intermediate size) must be
at least 512 and a multiple of 256. K is the number of routing slots per row
(1–32, at most 31 with post-scaling). The EP8 example uses H=5120, I=2304,
K=6 and 48 routed experts per rank.

| Name | Type | Meaning and constraints |
| --- | --- | --- |
| `y` | Tensor | Writable BF16 or FP32 [T,H]. T must fit the registered capacity and be at most 4096. |
| `l1_weights`, `l2_weights` | Tensor pairs | Transformed routed gate/up [E,2I,H] and down [E,H,I], E local experts. FP4 packed in int8 with int16 scale pairs. |
| `sym_buffer` | deep_gemm.SymmBuffer | Fill the first T rows of FP8 E4M3 x [T,H], int16 x_sf [T,H/64], int64 topk_idx [T,K] and FP32 topk_weights [T,K]. Use global expert IDs in [0, 8E) or -1 to skip a slot. Valid IDs must be unique per row. |
| `shared_l1_weights`, `shared_l2_weights` | Tensor pairs | Transformed shared gate/up [2I,H] and down [H,I] for one shared expert. FP8 E4M3 with int16 scale pairs. |
| `activation_clamp` | float or None | Nonnegative SwiGLU limit. Default None disables clamping. |
| `shared_routed_post_scale` | float or None | Optional finite multiplier. Default None. |
| `num_ai_cores` | int or None | Positive even count up to the active count (at most 32). Default None selects the launch size. |
| `impl` | str | `auto` (default) or `deep_gemm`. |

Weight shapes above are logical. Pack each gate/up and down pair with
`deep_gemm.transform_weights_for_mega_moe` once. Each int16 scale word holds
two E8M0 exponents covering 32 values each.

## Return value

| Type | Effect |
| --- | --- |
| None | Writes the combined output in place to `y`. |

## deep_gemm

Create buffers in the same order on all ranks and agree on scale and core count.
Keep buffers alive through stream completion. Call `destroy()` after the last
use. Registered memory stays pooled until process exit. The EP8 post-scale path
defaults to 20 cores on 28-core hardware. Compare with 28 for larger batches.

## Example

```python
from sgl_kernel_npu.operators.moe import fp8_fp4_mega_moe

fp8_fp4_mega_moe(
    y, gate_up, down, buffer,
    shared_l1_weights=shared_gate_up,
    shared_l2_weights=shared_down,
    activation_clamp=10.0, shared_routed_post_scale=1.5,
    impl="deep_gemm",
)
```

With the provider and this version of sgl-kernel-npu installed, run the
[complete example](../../../../../tests/python/operators/moe/fp8_fp4_mega_moe_worker.py)
from the repository root. It creates weights, inputs and an HCCL process group
and tests both automatic and explicit backend selection.
Set `DG_EP8_NETWORK_LAYER_INDEX=0` if the local UBMEM links use layer 0.

```bash
export HCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo
torchrun --standalone --nproc-per-node=8 tests/python/operators/moe/fp8_fp4_mega_moe_worker.py
```
