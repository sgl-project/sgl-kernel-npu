# causal_conv1d

## Hardware support

| Implementation | arch 2201 | arch 3510 |
| --- | --- | --- |
| `ascendc` | Supported | Supported |
| `cce` | Not supported | Supported |
| `torch_native` | Supported | Supported |

## Signature

The default `auto` uses the same entry point as `ascendc`.

```python
from sgl_kernel_npu.operators.mamba import causal_conv1d

def causal_conv1d(
    x, weight, conv_states,
    bias=None, query_start_loc=None, cache_indices=None,
    has_initial_state=None, num_accepted_tokens=None,
    activation_mode=0, pad_slot_id=-1, run_mode=0,
    *, impl="auto",
):
    ...
```

## Description

Computes per-channel causal 1D convolution with optional bias and SiLU,
for prefill and integrated update. Let `Z` concatenate `K-1` history rows
and the current input in time order:

```text
u[t,d] = sum(Z[t+j,d] * weight[j,d], j=0..K-1) + bias[d]
y[t,d] = u[t,d]                              if activation_mode == 0
         u[t,d] / (1 + exp(-u[t,d]))          otherwise
```

Omit bias when absent. Output is cast to `x.dtype`. `conv_states` is updated
in place with raw inputs/history, not convolution or activation results.

## Parameters and return value

`B` is the sequence count, `L` a common sequence length, `T` the packed token
count, `D` the channel count, `K` the convolution width, and `S` the state
capacity per slot. Input layout is token-major.

| Parameter | Shape / type | Description |
| --- | --- | --- |
| `x` | `[T,D]` or `[B,L,D]` | Contiguous BF16 or FP16. |
| `weight` | `[K,D]` | Contiguous, same dtype as `x`; `K` is 2, 3 or 4. |
| `conv_states` | `[slots,S,D]` | Same dtype as `x`, updated in place. See prefill layout below. |
| `bias` | `[D]` or `None` | Optional channel bias with `x.dtype`; default `None`. |
| `query_start_loc` | `[B+1]` or `None` | Packed sequence boundaries. Required for 2D input; ignored for 3D input. |
| `cache_indices` | `[B]` or `None` | Sequence-to-slot mapping; defaults to slot `b` for sequence `b`. |
| `has_initial_state` | `[B]` or `None` | Nonzero after int64 conversion makes prefill read history; defaults to no history. Ignored by update. |
| `num_accepted_tokens` | `[B]` or `None` | Converted to int32; selects speculative history only for update with `K == 4`. |
| `activation_mode` | `int`, default `0` | Any nonzero value enables SiLU. |
| `pad_slot_id` | `int`, default `-1` | Skips sequences whose explicit cache index equals this value. |
| `run_mode` | `int`, default `0` | `1` selects integrated update; other values select prefill. |
| `impl` | `str`, default `"auto"` | Keyword-only; `auto`, `ascendc`, `cce` or `torch_native`. |

| Return value | Shape | Dtype | Description |
| --- | --- | --- | --- |
| `y` | Same as `x` | Same as `x` | Newly allocated output; state is written through `conv_states`. |

Empty optional tensors are treated as absent; 2D inputs still require valid
sequence boundaries. Indices, boundaries and capacity must be valid, with at
least `K-1` history rows per live slot. Sequences should use separate cache slots.
Padded sequences leave state unchanged and output rows uninitialized. The
default slot mapping does not check `pad_slot_id`.

For packed update, the Ascend C backend reads both index tensors directly when
they are contiguous 1D int32 tensors. Other inputs follow the existing int64
conversion.

## State updates

- Prefill: read `state[slot,:K-1]` when the initial-state flag is nonzero,
  otherwise use zero history. Write the last `K-1` concatenated rows to the
  first `K-1` state rows.
- Ordinary update: always read existing history; use the same writeback rule.
- Update with a nonempty accepted tensor and `K == 4`: set
  `o = min(max(accepted[b]-1,0),S-3)` and read old `state[slot,o:o+3]`.
  If `S >= 2+L`, write `[old_state[o+1],old_state[o+2],X]` to the first `2+L`
  rows; otherwise use ordinary writeback. Accepted counts do not truncate the
  calculation; `K == 2/3` uses ordinary update.

Unwritten state rows and unused slots remain unchanged. Update is implemented
inside this operator.

## ascendc backend

- Requires all tensors on the same NPU and contiguous `x` and `weight`.
- For prefill (`run_mode=0`), a view such as `pool[:, -(K - 1):, :]` can use strides `[pitch, D, 1]` with `pitch >= S * D` divisible by 16 elements. Each slot holds at least `K - 1` rows. Only the first `K - 1` rows of each selected slot in the view are updated. Update mode still requires contiguous state.
- Reads optional bias and metadata as dense physical spans after dtype conversion,
  without logical-stride reordering; callers should provide sufficient contiguous storage.

## torch_native backend

- Uses independent PyTorch operations with FP32 accumulation before bias, SiLU
  and output casting.
- Preserves history selection, state updates and optional-argument semantics.

## Example

Uses the existing BF16 prefill configuration and its corresponding ordinary
update configuration. Each backend owns its state pool.

```python
import torch
import torch_npu

from sgl_kernel_npu.operators.mamba import causal_conv1d

x = torch.randn(2, 6, 4096, device="npu", dtype=torch.bfloat16)
weight = torch.randn(4, 4096, device="npu", dtype=x.dtype)
state = torch.randn(8, 3, 4096, device="npu", dtype=x.dtype)
state_ref = state.clone()
inputs = dict(
    x=x, weight=weight,
    cache_indices=torch.tensor([0, 1], device="npu", dtype=torch.int64),
    has_initial_state=torch.tensor([False, False], device="npu"),
)
y = causal_conv1d(**inputs, conv_states=state)  # auto: ascendc, prefill
y_ref = causal_conv1d(**inputs, conv_states=state_ref, impl="torch_native")
print(y.shape, y_ref.shape)  # torch.Size([2, 6, 4096])

# Integrated update starts from the state written by each backend's prefill.
y_update = causal_conv1d(**inputs, conv_states=state, run_mode=1)
y_update_ref = causal_conv1d(
    **inputs, conv_states=state_ref, run_mode=1, impl="torch_native"
)
print(y_update.shape, y_update_ref.shape)
```

## CCE

`impl="cce"` supports arch35, BF16, K=3 and positive D divisible by 128 with D<=2048.
Both dense `[B,L,D]` and packed `[T,D]` input use one CCE launch for the batch.
Packed input requires `query_start_loc[B+1]`; valid monotonic boundaries must span `[0,T]`.
Optional cache_indices and has_initial_state are interpreted on device; metadata must be one-dimensional NPU INT32/INT64/BOOL tensors, converted to INT64 on device as needed.
Active cache slots must be distinct and in range. Explicit pad slots and empty sequences leave state untouched; pad output is undefined.
Prefill honors initial-history flags; ordinary update always reads history. Only the first two state rows are updated and extra rows remain unchanged.
Bias and SiLU execute before BF16 output rounding in the same kernel. K=4 speculative update and FP16/FP32 are unsupported; auto remains ascendc.
The existing test_causal_conv1d cases are reused, with a packed replay of each supported dense CCE case, without adding parameter combinations.
