# mega_moe

## Hardware support

| impl | arch22 (A3 test target) | arch35 (A5) |
| --- | --- | --- |
| `auto` | `cann_ops_transformer` (bundled provider, installed fallback) | `cann_ops_transformer` (bundled provider, installed fallback) |
| `ascendc` | Supported (A3 validated) | Unsupported |
| `cann_ops_transformer` | Supported | Supported |

Registration is restricted to ARCH22 and ARCH35. A5 accuracy and interface tests passed; the vendored ascendc implementation passed an A3 accuracy/performance matrix (`tests/python/operators/moe/test_mega_moe_arch22.py`, run with `-m extra_checks`).

The vendored ascendc path requires CANN 9.1.0 or 9.2.0 with matching PyTorch/torch_npu and no `cann_ops_transformer` install. The `cann_ops_transformer` path requires CANN 9.2.0, matching PyTorch/torch_npu and a provider exporting MegaMoe, including its `ninja` JIT dependency. Registration does not certify every provider version or input mode.

## Signature

```python
from sgl_kernel_npu.operators.moe import mega_moe
mega_moe(*args, impl="auto", **kwargs)
```

`auto` selects `cann_ops_transformer` on both arch22 and arch35: it first imports the bundled `sgl_ops_transformer_megamoe` profile provider and falls back to an installed `cann_ops_transformer` provider when that bundle is unavailable. `impl="ascendc"` remains available on arch22 for the vendored implementation. The first provider call imports the provider and caches its functions. Import and execution failures propagate; an unknown impl fails before provider import.

## Description

Dispatch tokens to expert ranks, compute FFNs, then combine weighted results. Unquantized SwiGLU semantics follow below (g/u split the first projection). Quantization, rounding and saturation follow the installed provider; this wrapper performs no numerical conversion.

`y[t] = sum_k routing[t,k] * (silu(g[t,e]) * u[t,e]) @ W2[e]`, `e = ids[t,k]`, `[g,u] = x[t] @ W1[e]`.

## Parameters and return value

Defaults in the parameter table refer to the pinned provider linked below. The public signature remains `(*args, impl="auto", **kwargs)` and only defines the `impl` default; other provider options pass through unchanged. See the original document for additional optional parameters.

| Parameter | Default | Type, shape and constraints |
| --- | --- | --- |
| `x` | Required | NPU Tensor `[T,H]`; BF16 only on the ascendc path (provider path also accepts FP16). A3 uses buffer capacity T and caller padding; A5 uses actual token length. |
| `topk_ids` | Required | NPU int32 `[T,K]`, global expert IDs; E must be divisible by EP world size. |
| `topk_weights` | Required | NPU `[T,K]`; tested FP32 on A3, BF16/FP32 on A5. |
| `l1_weights`, `l2_weights` | Required | Local expert TensorLists; A3 BF16 `[H,2I]` / `[I,H]` ND and INT8/INT4 NZ (BF16 in NZ fails host tiling; the NZ BF16 signatures are A5-only); see backend notes for quantized/A5 layouts. |
| `sym_buffer` | Required | Live provider buffer for the same EP group and configuration. |
| `l1_weights_sf`, `l2_weights_sf` | `None` | Optional quantization scale TensorLists; omit/use None for BF16; must match quantized weights. |
| `l1_bias`, `l2_bias` | `None` | Optional compensation biases; used by A3 W4A8, must be None on A5. |
| `x_active_mask` | `None` | Optional A3 int8 `[T]` indicating active tokens; omit/use None on A5. |
| `activation` | `"swiglu"` | Tests cover `swiglu` and `situglu` (SiTU on A5). |
| `activation_params` | `None` | Optional dict, e.g. `beta`, `linear_beta`; defaults belong to the provider. |
| `weight1_type`, `weight2_type` | `None` | Provider enum for A5 FP4 weights; omit/use None otherwise. |
| `impl` | `"auto"` | Keyword-only, default `"auto"`; also accepts `"cann_ops_transformer"`. |

| Return | Description |
| --- | --- |
| `output` | NPU `[T,H]`; BF16 tests preserve x dtype; caller slices active A3 tokens. |
| `expert_token_nums` | Counts for local experts; count/cumulative format follows provider environment settings. Tests set `MOE_EXPERT_TOKEN_NUMS_TYPE=1`. |

## ascendc backend

`impl="ascendc"` runs on arch22 only. It is a source-faithful vendor of upstream ops-transformer MegaMoE (026e530a, registered as `SglMegaMoe`) and shares the `Mc2MoeContext` buffer ABI with the provider implementation, so symm buffers are interchangeable. Supported there: BF16 `x`, W8A8 / W4A8 / BF16 routed weights, A3 shared experts (including routed INT8 + shared BF16 mixed pairs) and the A3 CompactIndex fast path; see the test matrix for the validated case list. Activations: `swiglu`, `swiglustep`, `swigluoai`, `situglu`. FP8/FP4 weight types and the `scales` argument remain arch35-only. `x` must be bfloat16.

## cann_ops_transformer backend

Original operator documentation: [ops-transformer MegaMoE](https://gitcode.com/cann/ops-transformer/blob/e833181cec603620c2b167ce05e842e9cadf85b3/mc2/mega_moe/docs/torchapi_mega_moe.md). This pinned source describes provider signatures, defaults, quantization formulas and layout restrictions; use the documentation matching the installed provider version.

A3 coverage includes BF16 (ND weights), W8A8 and W4A8; A5 includes MXFP8 E4M3/E5M2, MXFP4 E2M1 and MXFP8-W4. A5 uses platform-specific weight layouts and ND E8M0 scales. FP4 storage must follow provider packing rules; A8W4-FP uses FRACTAL_NZ_C0_32. A3 weights cannot be reused directly on A5.

The interface intentionally retains `*args/**kwargs`, without redefining external provider defaults or constraints. Consult the matching provider version for exact restrictions.

## Example

```python
# Save as example.py; run: torchrun --standalone --nproc-per-node=4 example.py
import os
import torch
import torch.distributed as dist
import torch_npu
from sgl_kernel_npu.operators.moe import mega_moe, get_symm_buffer_for_mega_moe

torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
dist.init_process_group("hccl")
dist.all_reduce(torch.ones(1, device="npu"))
T, H, I, E, K = 32, 2048, 1024, 8, 4  # A3 BF16 example
local_experts = E // dist.get_world_size()
x = torch.randn(T, H, device="npu", dtype=torch.bfloat16)
ids = torch.arange(K, device="npu", dtype=torch.int32).expand(T, K).contiguous()
routing = torch.full((T, K), 1 / K, device="npu", dtype=torch.float32)
w1 = [torch_npu.npu_format_cast(torch.randn(H, 2*I, device="npu",
      dtype=torch.bfloat16) / H**0.5, 29) for _ in range(local_experts)]
w2 = [torch_npu.npu_format_cast(torch.randn(I, H, device="npu",
      dtype=torch.bfloat16) / I**0.5, 29) for _ in range(local_experts)]
buffer = None
try:
    buffer = get_symm_buffer_for_mega_moe(
        dist.group.WORLD, num_experts=E, num_max_tokens_per_rank=T,
        num_topk=K, hidden=H, intermediate_hidden=I,
        max_recv_token_num=0, dispatch_quant_mode=0,
        dispatch_quant_out_dtype=None, impl="cann_ops_transformer",
    )
    output, counts = mega_moe(
        x=x, topk_ids=ids, topk_weights=routing, l1_weights=w1, l2_weights=w2,
        sym_buffer=buffer, activation="swiglu", impl="cann_ops_transformer",
    )
    torch.npu.synchronize()
finally:
    if buffer is not None:
        torch.npu.synchronize()
        buffer.destroy()
    dist.destroy_process_group()
```

Distributed tests, the independent-reference exception and performance commands are in [MoE test README](../../../../../tests/python/operators/moe/README.md).
