# DCP AIV Q gather and output reduction

## Hardware support

| Implementation | arch22 (A2) | arch22 (A3) | arch35 (A5) |
| --- | --- | --- | --- |
| `ascendc` | Unsupported | Supported | Unsupported |
| `torch_native` | Unverified | Supported | Unverified |

The native implementation requires at least two same-host Ascend910_93 devices with direct HCCL window access between peers. Every rank executes the same sequence of operations and query counts. `auto` selects `ascendc`.

Validated with CANN 9.2.0 and PyTorch/torch_npu 2.13.0 on Ascend910_9362. Other CANN versions are unverified.

## Signatures

```python
DcpAivContext(process_group=None, capacity=32, *, heads_per_rank=16)
context.initialize()
dcp_aiv_gather_q(q_nope, q_rope, context, *, impl="auto")
dcp_aiv_output_reduce(output, maxima, sums, context, *, impl="auto")
context.close()
```

All three public names are exported by `sgl_kernel_npu.operators.attention`.

## Behavior

Q gather concatenates each rank's H local Q heads, ordered by rank within each query. Output reduction exchanges partial attention outputs. For partials from rank `r`, let `ell_r = maxima_r + log(sums_r)` and `w_r = softmax(ell)_r`. It computes `sum_r(w_r * output_r)` with FP32 accumulation, returns BF16 and keeps the destination's own H-head slice. The attention merge formula is unchanged.

| Parameter | Type | Description |
| --- | --- | --- |
| `process_group` | process group or `None` | At least two same-host ranks. `None` means WORLD. Set the current NPU before initialization. |
| `capacity` | positive `int` | Scratch chunk size, not a batch-size limit. Larger runtime `N` is processed in chunks. |
| `heads_per_rank` | positive integer | Local heads for scratch allocation, default 16. The actual H comes from the input and must match on all ranks. Each slot must fit at least one complete row. |
| `q_nope` | BF16 `[N,H,512]` | Unit inner stride; token/head strides and data address aligned to 32 bytes. |
| `q_rope` | BF16 `[N,H,64]` | Same device and alignment constraints. Contiguous, packed and head-major Q views are accepted. |
| `output` | contiguous BF16 `[N,H*peers,512]` | Partial attention outputs with destination heads grouped by rank. |
| `maxima`, `sums` | contiguous FP32 `[N,H*peers]` | Matching partial softmax statistics. |
| `context` | `DcpAivContext` | Native context initialized on the input device. |
| `impl` | `str` | `auto`, `ascendc` or `torch_native`; default `auto`. |

Q gather returns contiguous BF16 `[N,H*peers,512]` and `[N,H*peers,64]`. Output reduction returns contiguous BF16 `[N,H,512]`. Zero-query calls return empty tensors without advancing device synchronization state.

| Call | Return value |
| --- | --- |
| `context.initialize()` | The initialized context. |
| `dcp_aiv_gather_q(...)` | Tuple of the two contiguous BF16 gathered Q tensors. |
| `dcp_aiv_output_reduce(...)` | Contiguous BF16 merged output for this rank's heads. |
| `context.close()` | `None`. |

## ascendc backend

Initialize collectively before graph capture. Close collectively after all calls and graph replays finish. The context owns a private HCCL domain and mapped peer windows. Each call uses one AIV kernel for peer writes, synchronization and layout copying or weighted reduction, without SHMEM. The MC2 initialization lifecycle runs outside the graph; per-layer calls do not start an MC2 server.

Calls share device epochs. The caller must establish dependencies between different streams. Graph replay may update input values; each graph uses its captured query count. Communication and reduction within a chunk execute in sequence; this interface does not promise overlap between them.

## torch_native backend

Independent distributed PyTorch all-gather and tensor formulas. Requires the context's group/rank information, but not native `initialize()`. The process-group backend must support the input device.

## Example

```python
import os
import torch
import torch.distributed as dist
import torch_npu
from sgl_kernel_npu.operators.attention import DcpAivContext, dcp_aiv_gather_q

torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
dist.init_process_group("hccl")
context = DcpAivContext(capacity=32).initialize()
try:
    q = torch.randn(17, 16, 512, device="npu", dtype=torch.bfloat16)
    rope = torch.randn(17, 16, 64, device="npu", dtype=torch.bfloat16)
    gathered_q, gathered_rope = dcp_aiv_gather_q(q, rope, context)
finally:
    context.close()
    dist.destroy_process_group()
```

## Distributed validation

Run the same collective test sequence on every rank:

```bash
torchrun --standalone --nproc-per-node=4 -m pytest -m "" -q tests/python/operators/attention/test_dcp_aiv.py
```

Set `--nproc-per-node` to the local group size. Groups of 2, 3, 4, 8 and 16 ranks have been tested. The tests cover dynamic query counts, packed/head-major Q, empty softmax statistics, and mutable mixed Q/output graph replays. `-m ""` includes supplementary sizes marked `extra_checks`; omitting it selects the production and core edge cases. A single-process pytest invocation skips these collective tests.
