# mega_moe_a3

## Purpose

The arch22 (Atlas A3) in-tree implementation of `mega_moe`, impl name
`ascendc_a3`. It keeps the calling convention of the `cann_ops_transformer`
`mega_moe` operator, see [mega_moe](mega_moe.md). `impl="ascendc_a3"` selects it
directly; with `SGL_MEGA_MOE_A3_NATIVE=auto`, `impl="auto"` selects it on arch22
as well. The default `impl="auto"` is still the provider.

The symmetric communication window is still created by
`get_symm_buffer_for_mega_moe`; the kernel reads the window base of every rank
from the buffer's `context` tensor. This kernel and the provider can reuse one
buffer in sequence, never concurrently.

## Supported calls

| Item | Requirement |
| --- | --- |
| weights | int8, one FRACTAL_NZ tensor per expert, logical shapes `[hidden, 2*inter]` and `[inter, hidden]`, no bias |
| scales | per channel; uint64 with fp32 bits in the low word, or fp32 |
| x | bf16 `[capacity, hidden]`, `1 <= capacity <= 1024` |
| hidden / inter | multiples of 256, `hidden <= 4096`, `inter <= hidden` |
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
| `output` | bf16 `[capacity, hidden]`; rows whose mask is inactive are zero |
| `expert_token_nums` | int32 `[local_experts]`, (token, topk) pairs received per local expert |

The count follows the provider: every mask-active pair with a valid expert id is
counted, **including pairs whose routing weight is zero** (such a pair occupies
an empty slot on the target rank and takes no part in the GMM or the combine).
Skipping those pairs would make this return value differ from the provider, so
the `edge-zero-weight` case in
`tests/python/operators/moe/test_mega_moe_a3.py` guards it.

## Numerics

The quantization follows the provider: per-row dynamic int8 with
`q = rint(x * 127 / max|x|)`, GMM results scaled by the row scale and the channel
scale, activations stored as bf16 and quantized per row again.

That bf16 activation store is the only arithmetic difference from the provider,
which quantizes the fp32 activation directly. It makes the int8 input of the
second GMM differ by at most one least significant bit, a relative output
difference of at most `sqrt(f)/127` for a flipped fraction `f`, which stays under
1% once the bf16 output rounding is added. The tests apply a `rel_rms <= 1e-2`
bound plus an elementwise `rtol=1e-2` with `atol` at 5% of the reference RMS.

## Tests

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 python -m pytest -m extra_checks -v -s \
  tests/python/operators/moe/test_mega_moe_a3.py
```

The provider is the accuracy authority; the suite compares `impl="ascendc_a3"`
against `impl="cann_ops_transformer"`:

| Layer | Content |
| --- | --- |
| exact invariants | output shape/dtype, no NaN/Inf, inactive rows exactly zero, `expert_token_nums` equal to the provider's and to an independent routing histogram |
| accuracy | elementwise `rtol=1e-2` with `atol = 5%` of the provider RMS, plus `rel_rms <= 1e-2` |
| cost | both paths timed on identical inputs; `provider us / native us / speedup` is printed, and only a positive duration is required unless `SGL_MEGA_MOE_A3_MIN_SPEEDUP=<x>` is set |
| device-free cases | quantization rule, the four activation formulas and codes, the window layout (cross-checked against the C++ layout test), the agreement key, and the torch reference against a dense implementation |

The tolerances can be overridden with `SGL_MEGA_MOE_A3_TOL_RTOL`,
`SGL_MEGA_MOE_A3_TOL_ATOL_RMS` and `SGL_MEGA_MOE_A3_TOL_REL_RMS`; the defaults are
the ones in the table.

## Debugging

With `SGL_MEGA_MOE_A3_TIMING=1` the kernel writes per-phase cycle stamps into
an `int64[16, 128]` tensor, read back through
`sgl_kernel_npu.implementation.ascendc_a3.mega_moe_a3.last_phase_cycles()`.
In graph mode each configuration needs one eager call first.
