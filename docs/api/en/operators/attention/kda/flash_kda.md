# flash_kda

Inference only on ARCH35 with CANNBot DSL. Both `auto` and `cannbot_dsl` select the bundled ops-transformer implementation. No external ops-transformer package is needed.

## Hardware support

| Implementation | ARCH22 | ARCH35 |
| --- | --- | --- |
| `auto` | Unsupported | Supported |
| `cannbot_dsl` | Unsupported | Supported |

## Signature

```python
from sgl_kernel_npu.operators.attention.kda import flash_kda

def flash_kda(
    q,
    k,
    v,
    g,
    beta,
    metadata,
    initial_state=None,
    A_log=None,
    dt_bias=None,
    cu_seqlens=None,
    cu_seqlens_cpu=None,
    seqused=None,
    *,
    scale=128**-0.5,
    output_final_state=False,
    return_intermediate_states=False,
    use_qk_l2norm_in_kernel=True,
    use_gate_in_kernel=True,
    use_beta_sigmoid_in_kernel=True,
    allow_neg_eigval=False,
    disable_recompute=False,
    lower_bound=None,
    layout="TND",
    impl="auto",
):
    ...
```

## Parameters

| Name | Type and shape | Description |
| --- | --- | --- |
| `q, k` | `BF16 [T, Hq, 128]` | Contiguous queries and keys. |
| `v` | `BF16 [T, Hv, 128]` | Contiguous values. |
| `g` | `BF16 / FP32 [T, Hv, 128]` | Gate inputs. |
| `beta` | `BF16 / FP32 [T, Hv]` | Update weights before the optional sigmoid. |
| `metadata` | `INT32` | Schedule from flash_kda_metadata. |
| `initial_state` | `FP32 [B, Hv, 128, 128]` | Optional initial state in value-first order. |
| `A_log` | `FP32 [Hv]` | Log decay rates for fused gating. |
| `dt_bias` | `FP32 [Hv * 128]` | Optional flattened gate bias. |
| `cu_seqlens_cpu` | `optional` | Leave unset for device scheduling. |
| `cu_seqlens` | `INT32 [B+1]` | Packed offsets from 0 to T on the NPU. |
| `seqused` | `INT32 [B]` | Optional used lengths. Leave unset for packed TND. |
| `scale` | `float` | Query scale. |
| `output_final_state` | `bool` | Return the final state of each sequence. |
| `return_intermediate_states` | `bool` | Return states at chunk boundaries. |
| `use_qk_l2norm_in_kernel` | `bool` | Normalize queries and keys in the kernel. |
| `use_gate_in_kernel` | `bool` | Compute gates from raw inputs. |
| `use_beta_sigmoid_in_kernel` | `bool` | Apply sigmoid to beta. |
| `allow_neg_eigval` | `bool` | Allow negative eigenvalues in the update. |
| `disable_recompute` | `bool` | Upstream recomputation control. Keep the inference default. |
| `lower_bound` | `float / None` | Optional lower bound for the gate. |
| `layout` | `str` | Use TND for packed input. |
| `impl` | `str` | auto selects cannbot_dsl. |

## Returns

| Name | Type and shape | Description |
| --- | --- | --- |
| `out` | `BF16 [T, Hv, 128]` | Attention output. |
| `final_state` | `FP32 [B, Hv, 128, 128]` | None unless requested. |
| `chunk_states` | `BF16 [capacity, Hv, 128, 128]` | Padded chunk entry states or None. |

## `cannbot_dsl`

In eager TND inference with fused gating, the local host adapter checks the original schedule and launches the upstream staged or persistent kernel directly. Graph capture, other layouts, preprocessed gates and schedule misses use the upstream forward entry point.

For packed TND, pass contiguous BF16 Q/K [T, Hq, 128] and V [T, Hv, 128], where Hv is a multiple of Hq and at most 96. The fused path takes raw G [T, Hv, 128] and beta [T, Hv] in BF16 or FP32, FP32 A_log [Hv] and optional FP32 dt_bias. Supply the original [schedule](flash_kda_metadata.md) and device offsets. Leave cu_seqlens_cpu unset.

Returns BF16 output, optional FP32 final state [B, Hv, 128, 128], and optional BF16 chunk entry states. Disabled state outputs are None. For sequence i and zero-based chunk j, the TND state index is `cu_seqlens[i] // 64 + i + j`. Ignore unused slots.

The CANN 9.2.0 and 9.3.0 build profiles stage FlashKDA only for ARCH35.

Install the DSL runtime separately with `pip install cannbot-dsl==0.8.5` on Ascend 950. Version 0.8.0 lacks `from_tensor` and `cube_fill_l1_zero`.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.attention.kda import flash_kda, flash_kda_metadata

cu = torch.tensor([0, 64], dtype=torch.int32, device="npu")
metadata = flash_kda_metadata(cu, batch_size=1, nheads_qk=2, nheads_v=2, seqlens=64)
q, k, v, g = torch.randn(4, 64, 2, 128, device="npu", dtype=torch.bfloat16)
beta = torch.zeros(64, 2, device="npu", dtype=torch.float32)
out, final, _ = flash_kda(
    q, k, v, g, beta, metadata,
    A_log=torch.zeros(2, device="npu", dtype=torch.float32),
    cu_seqlens=cu,
    output_final_state=True,
)
print(out.shape, final.shape)
```
