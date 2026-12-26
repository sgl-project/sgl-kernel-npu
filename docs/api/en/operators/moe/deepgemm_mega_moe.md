# DeepGEMM MegaMoE

On Ascend 950 (ARCH35), use these two entry points together. The existing [CANN MegaMoE](mega_moe.md) has a different buffer and weight layout. Its default implementation stays unchanged.

## Hardware support

| Implementation | ARCH22 | ARCH35 (Ascend 950) |
| --- | --- | --- |
| `auto`, `deep_gemm` | Unsupported | Registered, device validation pending |
| `deep_gemm_pod` | Unsupported | Registered, device validation pending |

## Signature

```text
sgl_kernel_npu.operators.moe.get_deepgemm_mega_moe_buffer(
    group, num_experts, num_max_tokens_per_rank, num_topk, hidden, intermediate_hidden,
    *, impl="auto", **kwargs
)
sgl_kernel_npu.operators.moe.deepgemm_mega_moe(y, l1_weights, l2_weights, sym_buffer, *, impl="auto", **kwargs)
```

## deep_gemm

The default `auto` selects `deep_gemm`. Install the standalone `sgl-deepgemm-ascend` wheel from the Ascend 950 ZIP matching your CANN version and CPU architecture. Use only one package that provides `deep_gemm`. Both builds below use PyTorch 2.13.0 and TileLang 0.1.15.

| CANN | Wheel version suffix | Available operators |
| --- | --- | --- |
| 9.2.0 | `.torch2.13.0.cann92.nosyrk` | All bindings except `batched_syrk` |
| 9.3.0.P250 | `.torch2.13.0.full` | All bindings |

The full wheel requires `aclnnGemmSyrk` at import time, even when calling only MegaMoE. CANN 9.2 lacks this symbol. Both builds include MegaMoE, MegaGate, MegaMHC, GEMM, einsum, paged MQA and experimental projections. The two wrappers on this page cover MegaMoE.

## deep_gemm_pod

Select `impl="deep_gemm_pod"` for the separate [POD namespace](https://github.com/AkiYangDev/DeepGEMM-Ascend/blob/e6f54c1d3b4e3884c92ce3e4b5725abbfcaa51b3/docs/megamoe-pod-inference.md). It can coexist with a full DeepGEMM installation. Use the same implementation on every rank for allocation, views and execution. Neither entry point falls back to another provider.

## Parameters and return values

The A8W4 example uses contiguous NPU tensors. Let `E` be the global expert count, `L` the local count, `T` the token count, `K` the number of routes, `H` the hidden size and `I` the expert intermediate size.

| Argument | Default | Type and constraints |
| --- | --- | --- |
| `group` | Required | Initialized HCCL process group, with `E` divisible by its size |
| `num_experts`, `num_max_tokens_per_rank`, `num_topk` | Required | Positive integers for `E`, local capacity ≥ `T` and `K` |
| `hidden`, `intermediate_hidden` | Required | Positive integers `H` and `I` compatible with the provider layout |
| `num_shared_experts`, `base` | `0`, `None` | Local shared expert count and optional buffer from the same group and provider |
| `y` | Required | Preallocated BF16 output `[T,H]` for the example |
| `l1_weights`, `l2_weights` | Required | Transformed routed pairs. Before conversion the packed int8 FP4 tensors are `[L,2I,H/2]` and `[L,H,I/2]` |
| `sym_buffer` | Required | Live buffer returned by the selected provider |
| `shared_l1_weights`, `shared_l2_weights` | `None` | Transformed shared pairs. One FP8 expert uses `[2I,H]` and `[H,I]` before conversion |
| `low_latency`, `shared_routed_post_scale` | `None` | Optional bool and finite float. Post-scaling requires shared A8W4 and no fused RMSNorm |
| `impl`, `**kwargs` | `"auto"`, empty | Keyword-only provider selection and options passed to the selected provider |

| Call | Return |
| --- | --- |
| `get_deepgemm_mega_moe_buffer` | Native `SymmBuffer` owned by the caller |
| `deepgemm_mega_moe` | `None`. Writes `y` in place |

With post-scaling, Combine computes the weighted sum of valid expert outputs, rounds it to BF16, multiplies by the supplied scale and adds the shared output. For each weight matrix, the packed int16 scale tensor retains the leading dimensions and has one entry per 64 logical input columns.

## Buffer and weight preparation

Call collectively on the initialized HCCL expert group before graph capture. Pass the global expert count, local token capacity, routes per token, hidden size and expert intermediate size. The result is the provider's native `SymmBuffer`. Use `base=root` for a compatible view on the same group. Views share storage. Use them sequentially and refill the inputs each time.

During model loading call `buf.transform_weights(gate_up, down)` once per expert set. Each argument is a pair of weight data and packed scales. For A8W4, use packed FP4 in int8 for routed experts and FP8 E4M3 for the shared expert, with two E8M0 scales per int16. See the [provider layouts and options](https://github.com/AkiYangDev/DeepGEMM-Ascend/blob/e6f54c1d3b4e3884c92ce3e4b5725abbfcaa51b3/deep_gemm/mega/inference.py#L194-L267).

## Execution

The provider writes `y[T,H]` in place and returns `None`. For the example below, stage FP8 activations `x[T,H]`, packed int16 scales `x_sf[T,H/64]`, int64 expert IDs `topk_idx[T,K]` and FP32 weights `topk_weights[T,K]`. Use `-1` for ignored routes. Low latency requires unique active experts per token and at most 4096 rows per rank within capacity. Passing `shared_routed_post_scale=1.0` selects weighting at Combine even with unit scale. Omit it for weighting before requantization.

On a single host with EP8 and one HCCL network layer, omit `low_latency` to use MTE automatically. No layer override is needed.

For the [pinned provider](https://github.com/AkiYangDev/DeepGEMM-Ascend/blob/e6f54c1d3b4e3884c92ce3e4b5725abbfcaa51b3/csrc/jit_kernels/mega_moe.hpp#L38-L55), single-host EP8 with `low_latency=True` uses MTE on 28-core devices and defaults to up to 20 cores. On 32-core devices this path requires URMA V0 and all 32 cores. Use the same mode and core count on every rank.

## EP8 example

Assume an initialized group, weight pairs, quantized inputs and a preallocated BF16 output. In a serving loop reuse the buffer and transformed weights. Synchronize only at teardown after the last graph replay, then destroy views and the root before closing the group. The provider can keep the allocation pooled.

```python
import torch
from sgl_kernel_npu.operators.moe import (
    deepgemm_mega_moe,
    get_deepgemm_mega_moe_buffer,
)

impl = "deep_gemm"
buf = get_deepgemm_mega_moe_buffer(
    group, num_experts=384, num_max_tokens_per_rank=4096, num_topk=6,
    hidden=5120, intermediate_hidden=2304, num_shared_experts=1, impl=impl,
)
try:
    routed = buf.transform_weights(routed_up, routed_down)
    shared = buf.transform_weights(shared_up, shared_down)
    rows = y.size(0)
    buf.x[:rows].copy_(x_fp8)
    buf.x_sf[:rows].copy_(x_sf)
    buf.topk_idx[:rows].copy_(ids)
    buf.topk_weights[:rows].copy_(weights)
    deepgemm_mega_moe(
        y, *routed, buf, impl=impl,
        shared_l1_weights=shared[0], shared_l2_weights=shared[1],
        shared_routed_post_scale=1.0,
    )
finally:
    torch.npu.synchronize()
    buf.destroy()
```

After installing `sgl-kernel-npu` and the standalone wheel, run the [complete example](../../../../../tests/python/operators/moe/deepgemm_mega_moe_ep8.py) from the repository root. It varies the active route count from one to six, assigns a different weight to each slot and checks the BF16 output at scales 0, 1 and 1.5.

```bash
torchrun --standalone --nproc-per-node=8 tests/python/operators/moe/deepgemm_mega_moe_ep8.py --impl deep_gemm
```

If you installed the separate POD package, use `impl = "deep_gemm_pod"` in Python and `--impl deep_gemm_pod` in the command above.
