# deepgemm_mega_moe

## Hardware support

| impl | arch22 | arch35 |
| --- | --- | --- |
| `auto` | Unsupported | Supported (`deep_gemm`) |
| `deep_gemm` | Unsupported | Supported |

## Signature

```python
from sgl_kernel_npu.operators.moe import (
    deepgemm_mega_moe,
    get_deepgemm_mega_moe_buffer,
    get_deepgemm_mega_moe_capabilities,
    transform_weights_for_mega_moe,
)

get_deepgemm_mega_moe_capabilities(*, impl='auto')
deepgemm_mega_moe(y, l1_weights, l2_weights, sym_buffer, *, shared_routed_post_scale=None,
    num_ai_cores=None, impl='auto', **kwargs)
get_deepgemm_mega_moe_buffer(group, num_experts, num_max_tokens_per_rank, num_topk,
    hidden, intermediate_hidden, *, num_shared_experts=0, base=None, impl='auto')
transform_weights_for_mega_moe(l1_weights, l2_weights, *, impl='auto')
```

`auto` loads the separately installed DeepGEMM-Ascend package on first use.

## Description

Use MXFP8 activations, FP4 routed experts and optional FP8 shared experts. Pack weights before allocating the EP workspace. Each expert computes `down(SiLU(gate(x)) * up(x))`. With `shared_routed_post_scale`, Combine rounds the weighted routed sum to BF16, scales it and adds the unscaled shared output. Omitting this option preserves the backend's default quantization order. Even an explicit 1 selects the post-scale path.

## Parameters and return value

E and L count global and local experts. T counts active rows, H and I are the hidden and intermediate widths and K is the number of routes per row. Use one NPU per process.

| Parameter | Type, shape and constraints |
| --- | --- |
| `group` | Initialized HCCL process group. Allocate and launch in the same order on all ranks |
| `num_experts`, `num_max_tokens_per_rank`, `num_topk` | E must divide evenly across ranks. Use a positive capacity, 0 ≤ T ≤ capacity and 1 ≤ K ≤ 32 |
| `hidden`, `intermediate_hidden`, `num_shared_experts` | H is a positive multiple of 512. I is a multiple of 256 and at least 512. Shared count is 0 (default), 1 or 2 |
| `base` | Optional live buffer on the same group with sufficient storage. Serialize views and refill inputs between uses |
| `l1_weights`, `l2_weights` | Contiguous gate/up and down `(weight, scale)` pairs before packing. Routed int8 weights store two E2M1 values per byte in `[L,2I,H/2]` and `[L,H,I/2]`. One shared expert uses E4M3 `[2I,H]` and `[H,I]` |
| Scales | int16 pairs of E8M0 values. One scale per 32 logical input elements, last dimension equal to logical input width divided by 64 |
| `sym_buffer` | DeepGEMM workspace. Stage E4M3 activations in `x`, paired scales in `x_sf` and the first `[T,K]` int64 IDs and FP32 weights in `topk_idx` and `topk_weights` |
| `y` | Caller-owned contiguous BF16 or FP32 `[T,H]` output written in place |
| `shared_routed_post_scale`, `num_ai_cores` | Optional float scale and integer grid size. Both default to `None`, leaving the backend option unset. |
| `impl`, `**kwargs` | `impl` defaults to `auto`. Extra options include packed `shared_l1_weights`, `shared_l2_weights` and bool `low_latency`. |

| Function | Return value |
| --- | --- |
| `get_deepgemm_mega_moe_capabilities` | Named tuple with `num_cores` (int), `supports_num_ai_cores` and `supports_post_scale` (bool). Select the device before the first query. The result is cached per process. |
| `get_deepgemm_mega_moe_buffer` | Caller-owned `SymmBuffer` |
| `transform_weights_for_mega_moe` | Packed gate/up and down pairs |
| `deepgemm_mega_moe` | `None`. The operator writes into `y`. |

## deep_gemm

Allocate collectively before graph capture. Agree on launch mode and scale across ranks. Use `low_latency=False` for the general path. Low latency requires at most 4,096 local rows and distinct experts per token. Use general Combine for repeated routes. `shared_routed_post_scale` requires shared weights and K < 32 because the shared result uses one mask bit. Empty ranks still call the operator with `y` of shape `[0,H]`. Wait for all calls and graph replays before `buf.destroy()`. Keep DeepGEMM and CANN workspaces and packed weights separate.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators import moe

torch.npu.set_device(0)
caps = moe.get_deepgemm_mega_moe_capabilities(impl="auto")
print(caps.num_cores, caps.supports_post_scale)

def fp4(n, k):
    weights = torch.zeros((48, n, k // 2), dtype=torch.int8, device="npu")
    scales = torch.full((48, n, k // 64), 0x7F7F, dtype=torch.int16, device="npu")
    return weights, scales

gate_up, down = moe.transform_weights_for_mega_moe(
    fp4(4608, 5120), fp4(5120, 2304), impl="deep_gemm"
)
```

Run the [complete example](../../../../../tests/python/operators/moe/deepgemm_mega_moe_worker.py) from the repository root. It builds deterministic weights and routes, uses `auto`, checks the BF16 output and releases the buffer.

```bash
torchrun --standalone --nproc-per-node=1 tests/python/operators/moe/deepgemm_mega_moe_worker.py
```
