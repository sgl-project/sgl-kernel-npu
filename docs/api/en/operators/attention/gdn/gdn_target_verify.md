# gdn_target_verify

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | Supported | Supported |
| `torch_native` | Supported | Supported |

## Signature

`auto` selects `triton`.

```python
from sgl_kernel_npu.operators.attention.gdn import gdn_target_verify


def gdn_target_verify(
    *,
    A_log=None,
    dt_bias=None,
    q,
    k,
    v,
    a,
    b,
    initial_state_source,
    initial_state_indices,
    intermediate_states_buffer,
    intermediate_state_indices,
    cache_steps,
    scale=None,
    use_qk_l2norm=True,
    l2norm_eps=1e-6,
    gates_are_preactivated=None,
    z=None,
    norm_weight=None,
    norm_eps=1e-6,
    gate_act="silu",
    impl="auto",
): ...
```

## Description

Runs fixed-width Gated DeltaNet (GDN) speculative verification: optionally L2-normalizes Q and K, decays the recurrent FP32 state per value head, applies the gated delta update, projects each updated state onto Q, and optionally applies fused gated RMSNorm (`silu` or `sigmoid`). Initial states are read-only; per-step snapshots are written to selected scratch slots (supporting zero-copy ping-pong commit), negative source indices select zero state, and negative destination indices skip snapshot writes. Raw or preactivated gates, grouped query/key heads, and strided QKV/Z/state views are supported.

## Parameters and return value

All tensors must be on the same NPU device.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `A_log` | Tensor or None | `None` | Floating `[Hv]` (or equivalent singleton-expanded shape) decay weights; required when `gates_are_preactivated` is False. |
| `dt_bias` | Tensor or None | `None` | Floating `[Hv]` gate bias; required when `gates_are_preactivated` is False. |
| `q` | Tensor | `Required` | Floating `[1,tokens,Hq,K]` queries; strided views supported. |
| `k` | Tensor | `Required` | Floating `[1,tokens,Hk,K]` keys; strided views supported. |
| `v` | Tensor | `Required` | Floating `[1,tokens,Hv,V]` values; `Hv` divisible by `Hq` and `Hk`. |
| `a` | Tensor | `Required` | Floating `[tokens,Hv]` gate input, with an optional leading singleton shared with `b`. |
| `b` | Tensor | `Required` | Floating `[tokens,Hv]` beta input, with an optional leading singleton shared with `a`. |
| `initial_state_source` | Tensor | `Required` | Read-only FP32/BF16/FP16 `[pool,Hv,V,K]` initial states; strided V/K supported. |
| `initial_state_indices` | Tensor | `Required` | INT32/INT64 `[batch]` source slots; negative selects zero state. |
| `intermediate_states_buffer` | Tensor | `Required` | Writable `[scratch,cache_steps,Hv,V,K]` snapshot buffer, matching `initial_state_source` dtype and non-aliasing. |
| `intermediate_state_indices` | Tensor | `Required` | INT32/INT64 `[batch]` destination slots; negative skips writes. |
| `cache_steps` | int | `Required` | Positive steps per request; `tokens` must be divisible by it. |
| `scale` | float or None | `None` | Query scaling; defaults to `K**-0.5` and must be positive. |
| `use_qk_l2norm` | bool | `True` | Whether to apply Q/K L2 normalization in-kernel. |
| `l2norm_eps` | float | `1e-6` | Epsilon for Q/K L2 normalization. |
| `gates_are_preactivated` | bool or None | `None` | True: `a` is log-decay and `b` is sigmoid output; None infers True when both have leading singleton dimensions. |
| `z` | Tensor or None | `None` | Optional `[1,tokens,Hv,V]` output gate enabling fused gated RMSNorm. |
| `norm_weight` | Tensor or None | `None` | Optional `[V]` RMSNorm weight; must be provided iff `z` is provided. |
| `norm_eps` | float | `1e-6` | Epsilon for fused gated RMSNorm. |
| `gate_act` | str | `'silu'` | Activation for fused gated RMSNorm (`'silu'` or `'sigmoid'`). |
| `impl` | str | `'auto'` | `auto` selects `triton`; explicit backend selection. |

| Return | Type | Description |
| --- | --- | --- |
| result | Tensor | `[1,tokens,Hv,V]`, same dtype and device as `v`; updates `intermediate_states_buffer`. |

## triton backend

- Fuses Q/K L2 normalization, scalar-per-head GDN gating, `cache_steps` recurrent updates, and per-step snapshot writes in a single persistent 1D-grid launch bounded to `<= 32 KiB` state UB per tile (compatible with Atlas A2/A3 `192 KiB` UB and `NPUGraph`).
- When `z` and `norm_weight` are provided with even `V <= 128` and `K <= 128`, dispatches a single-launch 2-pass `V/2` fused gated RMSNorm kernel supporting both `silu` and `sigmoid`.
- Uses explicit strides and `int64` outer pool indexing for zero-copy strided QKV/Z and V/K-transposed state caches.

## torch_native backend

- Uses FP32 L2 normalization, softplus/sigmoid gating, einsum recurrence, and optional gated RMSNorm per request and step.
- Keeps recurrent intermediates in FP32 and casts outputs and snapshots to their destination dtypes on write.

## Example

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.attention.gdn import gdn_target_verify

q = torch.randn(1, 4, 16, 128, device="npu", dtype=torch.bfloat16)
k = torch.randn_like(q)
v = torch.randn(1, 4, 32, 128, device="npu", dtype=torch.bfloat16)
z = torch.randn_like(v)
a = torch.randn(4, 32, device="npu", dtype=torch.bfloat16)
b = torch.randn(4, 32, device="npu", dtype=torch.bfloat16)
initial = torch.zeros(2, 32, 128, 128, device="npu", dtype=torch.float32)
snapshots = torch.empty(2, 4, 32, 128, 128, device="npu", dtype=torch.float32)
slot = torch.tensor([0], device="npu", dtype=torch.int32)
y = gdn_target_verify(
    A_log=torch.zeros(32, device="npu", dtype=torch.float32),
    dt_bias=torch.zeros(32, device="npu", dtype=torch.float32),
    q=q,
    k=k,
    v=v,
    a=a,
    b=b,
    initial_state_source=initial,
    initial_state_indices=slot,
    intermediate_states_buffer=snapshots,
    intermediate_state_indices=slot,
    cache_steps=4,
    gates_are_preactivated=False,
    z=z,
    norm_weight=torch.ones(128, device="npu", dtype=torch.float32),
    gate_act="sigmoid",
    impl="triton",
)
```
