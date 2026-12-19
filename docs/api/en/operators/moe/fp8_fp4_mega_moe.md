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

For the default path, install [DeepGEMM-Ascend](https://github.com/deepseek-ai/DeepGEMM-Ascend) separately in the worker environment.
On arch35, `auto` calls `deep_gemm.fp8_fp4_mega_moe` with `low_latency=True`.
The single-node EP8 kernel dispatches FP8 inputs, runs FP4 routed experts and
one FP8 shared expert, then combines their results. Use the same package to
pack weights and create the symmetric buffer. The buffer returned by
[get_symm_buffer_for_mega_moe](get_symm_buffer_for_mega_moe.md) has a different layout.

[Upstream at fd5d22d](https://github.com/deepseek-ai/DeepGEMM-Ascend/tree/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7)
requires 32 AI cores and applies routing weights before FP8 requantization.
Leave both extension options at `None` for this version. The wrapper forwards
only explicitly requested options. An unsupported keyword raises `TypeError`.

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

For [Ascend/sglang #1603](https://github.com/Ascend/sglang/pull/1603), build the
[optional EP8 wheel](../../../../../python/deep_gemm/README.md#build) from this
checkout. It implements the routing order needed by the adapter. The upstream
package and this wheel both import as `deep_gemm`. Install only one per environment.

Create buffers in the same order on all ranks. Keep them alive through stream
completion, then call `destroy()`. All ranks must use the same options.

With a backend that supports `shared_routed_post_scale`, Combine weights the
routed outputs, rounds the sum to BF16, multiplies it by the scale in FP32 and
adds the shared output. Even `1.0` selects this order. Omitting it preserves
the backend default.

The EP8 implementation adapts the [MegaMoE inference path at 501ed15](https://github.com/baimangmang3/DeepGEMM-Ascend-public/tree/501ed15b12bf1fcaf4adbf1fccb9d38f9fc9293e).
The kernel must move routing weights past FP8 rounding. Scaling the final
output in Python cannot recover the discarded bits and would also scale
the shared expert. The optional wheel applies this change only when a
post-scale is supplied.

For single-node MTE, the default network layer is 1. Set
`DG_EP8_NETWORK_LAYER_INDEX=0` only on nodes exposing UBMEM on layer 0.
Low-latency MTE defaults to 20 cores on a 28-core device, independent of EP
size or routing order. Other MTE calls use all active cores. An explicit
`num_ai_cores` overrides the default.

## Example

```python
from sgl_kernel_npu.operators.moe import fp8_fp4_mega_moe

fp8_fp4_mega_moe(
    y, gate_up, down, buffer,
    shared_l1_weights=shared_gate_up,
    shared_l2_weights=shared_down,
    activation_clamp=10.0,
    impl="deep_gemm",
)
```

After installing sgl-kernel-npu and one provider, run the [EP8 example](../../../../../tests/python/operators/moe/fp8_fp4_mega_moe_worker.py)
from the repository root on a supported eight-device node. It checks BF16 outputs against a CPU reference.

```bash
export HCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo
torchrun --standalone --nproc-per-node=8 tests/python/operators/moe/fp8_fp4_mega_moe_worker.py
```
