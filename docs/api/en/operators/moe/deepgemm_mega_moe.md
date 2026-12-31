# deepgemm_mega_moe

## Hardware support

| impl | arch22 | arch35 |
| --- | --- | --- |
| `auto` | Unsupported | Supported |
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

On arch35, `auto` selects `deep_gemm` and loads the separately installed DeepGEMM-Ascend package on first use.

## Description

Use MXFP8 activations, FP4 routed experts and optional FP8 shared experts. Pack weights before allocating the EP workspace. Each expert computes `down(SiLU(gate(x)) * up(x))`. With `shared_routed_post_scale`, Combine rounds the weighted routed sum to BF16, scales it and adds the unscaled shared output. Omitting this option preserves the backend's default quantization order. Even an explicit 1 selects the post-scale path.

## Parameters and return value

Use one NPU per process. T is the local token count, L the number of local routed experts and S the combined intermediate width of all shared experts.

| Parameter | Default | Type, shape and constraints |
| --- | --- | --- |
| `group` | Required | Initialized HCCL process group. All ranks allocate and launch in the same order. |
| `num_experts` | Required | Integer E, the global routed expert count. Split evenly across ranks. |
| `num_max_tokens_per_rank` | Required | Positive integer capacity per rank, at least T. |
| `num_topk` | Required | Integer K in `[1,32]`. |
| `hidden` | Required | Integer H, a positive multiple of 512. |
| `intermediate_hidden` | Required | Integer I, a multiple of 256 and at least 512. |
| `num_shared_experts` | `0` | Integer number of replicated shared experts (0, 1 or 2). |
| `base` | `None` | Live `SymmBuffer` on the same group with sufficient storage. Serialize uses and refill the inputs. |
| `l1_weights`, `l2_weights` | Required | Gate/up and down tensor pairs. Supply the raw pairs below to the packing function and its packed outputs to the launch function. |
| `sym_buffer` | Required | Live `SymmBuffer`. Stage E4M3 activations in `x`, paired scales in `x_sf` and `[T,K]` int64 IDs and FP32 weights in `topk_idx` and `topk_weights`. |
| `y` | Required | Contiguous BF16 or FP32 NPU tensor `[T,H]` written in place. |
| `shared_routed_post_scale` | `None` | Float scaling the routed sum before the shared addition. Leave unset for the backend default. |
| `num_ai_cores` | `None` | Integer launch grid size. Leave unset for the backend default. |
| `impl` | `"auto"` | String selecting `auto` or `deep_gemm`. |
| `**kwargs` | Optional | Optional backend arguments include packed pairs `shared_l1_weights` and `shared_l2_weights` and the boolean `low_latency`. |

Before packing, each `(weight, scale)` pair contains contiguous tensors on the same NPU. Each int8 stores two E2M1 values. Each int16 stores two E8M0 scales covering 64 input channels.

| Expert | Projection | Weight dtype and shape | Scale dtype and shape |
| --- | --- | --- | --- |
| Routed | gate/up | int8 `[L,2I,H/2]` | int16 `[L,2I,H/64]` |
| Routed | down | int8 `[L,H,I/2]` | int16 `[L,H,I/64]` |
| Shared | gate/up | E4M3 `[2S,H]` | int16 `[2S,H/64]` |
| Shared | down | E4M3 `[H,S]` | int16 `[H,S/64]` |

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
