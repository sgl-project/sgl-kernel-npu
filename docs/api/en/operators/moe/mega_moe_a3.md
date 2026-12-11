# mega_moe_a3

## Purpose

The arch22 (Atlas A3) in-tree implementation of `mega_moe`, impl name
`ascendc_a3`. It keeps the calling convention of the `cann_ops_transformer`
`mega_moe` operator, see [mega_moe](mega_moe.md). With
`SGL_MEGA_MOE_A3_NATIVE=auto`, `impl="auto"` selects it on arch22.

The symmetric communication window is still created by
`get_symm_buffer_for_mega_moe`; the kernel reads the window base of every rank
from the buffer's `context` tensor.

## Supported calls

| Item | Requirement |
| --- | --- |
| weights | int8, one FRACTAL_NZ tensor per expert, logical shapes `[hidden, 2*inter]` and `[inter, hidden]`, no bias |
| scales | per channel; uint64 with fp32 bits in the low word, or fp32 |
| x | bf16 `[capacity, hidden]`, `1 <= capacity <= 1024` |
| hidden / inter | multiples of 256, `hidden <= 4096` |
| experts | the global expert count is a multiple of 8 and `ep_size * num_experts * 4 <= 64 KB` |
| activation | `swiglu` (optionally clamped), `swiglustep`, `swigluoai`, `situglu` |
| window | the required bytes fit into `ccl_buffer_size`; the GLM-5.3-flash decode shape needs about 71 MB |

Any other call raises `MegaMoeA3NotSupported`; `impl="auto"` and
`impl="ascendc_a3"` then call `cann_ops_transformer` and emit a warning. Before
the first native call of a configuration, the ranks agree on the fallback with
one all-reduce so that no rank is left waiting inside the collective.

## Returns

| Value | Description |
| --- | --- |
| `output` | bf16 `[capacity, hidden]`; rows without a routed pair are zero |
| `expert_token_nums` | int32 `[local_experts]`, (token, topk) pairs received per local expert; pairs with zero routing weight are not counted |

## Numerics

The quantization follows the provider: per-row dynamic int8 with
`q = rint(x * 127 / max|x|)`, GMM results scaled by the row scale and the
channel scale, activations stored as bf16 and quantized per row again. The
hardware `Exp` / `Div` approximations differ from the provider's vector code, so
single elements may differ slightly; tests compare with relative error bounds.

## Debugging

With `SGL_MEGA_MOE_A3_TIMING=1` the kernel writes per-phase cycle stamps into
an `int64[16, 128]` tensor, read back through
`sgl_kernel_npu.implementation.ascendc_a3.mega_moe_a3.last_phase_cycles()`.
In graph mode each configuration needs one eager call first.
