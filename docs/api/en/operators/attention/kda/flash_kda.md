# flash_kda

Inference only on ARCH35 with CANNBot DSL. Both `auto` and `cannbot_dsl` select the bundled ops-transformer implementation. No external ops-transformer package is needed.

In eager TND inference with fused gating, the local host adapter checks the original schedule and launches the upstream staged or persistent kernel directly. Graph capture, other layouts, preprocessed gates and schedule misses use the upstream forward entry point.

For packed TND, pass contiguous BF16 Q/K [T, Hq, 128] and V [T, Hv, 128], where Hv is a multiple of Hq and at most 96. The fused path takes raw G [T, Hv, 128] and beta [T, Hv] in BF16 or FP32, FP32 A_log [Hv] and optional FP32 dt_bias. Supply the original [schedule](flash_kda_metadata.md) and device offsets. Leave cu_seqlens_cpu unset.

Returns BF16 output, optional FP32 final state [B, Hv, 128, 128], and optional BF16 chunk entry states. Disabled state outputs are None. For sequence i and zero-based chunk j, the TND state index is `cu_seqlens[i] // 64 + i + j`. Ignore unused slots.

The CANN 9.2.0 and 9.3.0 build profiles stage FlashKDA only for ARCH35.

Install the DSL runtime separately with `pip install cannbot-dsl==0.8.5` on Ascend 950. Version 0.8.0 lacks `from_tensor` and `cube_fill_l1_zero`.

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
