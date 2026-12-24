# o_proj_allreduce

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `ascendc` | A3 only | Unsupported |
| `torch_native` | A3 only | Unsupported |

Use 2, 4, 8 or 16 TP ranks on one A3 host with direct HCCS access between communicating peers. Both backends require a context from the full 2201 wheel with HCCL channel support. See the [build and verification instructions](../../../../../csrc/attention/o_proj_allreduce/README.md).

## Signature

```python
from sgl_kernel_npu.operators.attention import (
    OProjAllReduce,
    o_proj_allreduce,
    pack_o_proj_weight,
)


def o_proj_allreduce(
    x, packed, scale, offset, deq_scale, quant_bias, dynamic, ctx, *, impl="auto"
): ...
```

## Description

Before packing, call `OProjAllReduce.max_batch_size(weight, world_size)` with the local INT8 weight and TP group size. It returns the maximum row count after graph padding, or zero for an unsupported weight or group size. Device and HCCL availability are checked separately by `create`.

Returns the sum of the local W8A8 attention output projections as a BF16 tensor of shape `[M, N]`. The result already includes the TP AllReduce. With `impl="auto"`, the `ascendc` backend performs quantization, matrix multiplication and butterfly reduction in one kernel. For an independent accuracy check, `impl="torch_native"` unpacks the weights, runs TorchNPU quantization and matrix multiplication, then calls `dist.all_reduce` on the TP device group. Reduction order can affect BF16 rounding.

## Parameters and return value

All tensors must be on the current NPU. Provide contiguous, 32-byte aligned storage for `packed`, `deq_scale` and `quant_bias`.

| Argument | Contract |
| --- | --- |
| `x` | BF16 or prepared INT8 `[M, K]` with `1 ≤ M ≤ 8`. INT8 input skips activation quantization. |
| `packed` | Flat INT8 tensor from calling `pack_o_proj_weight(weight)` once on the local weight `[K, N]`. K must be a positive multiple of 64 up to 2048. N must be a positive multiple of 256 up to 6144. |
| `dynamic` | `False` for static quantization or `True` for per-token dynamic quantization. |
| `scale`, `offset` | Static mode takes one FP32 reciprocal activation scale and one FP32 offset. Dynamic INT8 input requires FP32 token scales `[M]`. Pass a single FP32 placeholder for each unused argument, namely `scale` for dynamic BF16 input and `offset` for both dynamic input types. |
| `deq_scale` | FP32 `[N]` dequantization scales in static mode or per-channel weight scales in dynamic mode. |
| `quant_bias` | INT32 `[N]` correction applied only on rank 0 in static mode. |
| `ctx` | After setting the current NPU, call `OProjAllReduce.create(tp_cpu_group, tp_device_group)` on every rank. Both groups must contain the same ranks in the same order. If creation returns `None`, use the ordinary TP path on all ranks. |

Submit calls on one stream per rank, with identical order, shapes, quantization modes and backends across ranks. Call `ctx.reset_stream()` before graph capture on a different stream. Release all graphs using the context, then call `ctx.close()` collectively before destroying the process groups. Propagate any errors after a collective starts.

## Example

Save as `example.py` and run `torchrun --standalone --nproc-per-node=2 example.py` on a single host.

```python
import os

import torch
import torch.distributed as dist
import torch_npu

from sgl_kernel_npu.operators.attention import (
    OProjAllReduce,
    o_proj_allreduce,
    pack_o_proj_weight,
)

torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
dist.init_process_group("gloo")
try:
    tp_cpu_group = dist.group.WORLD
    tp_device_group = dist.new_group(backend="hccl")
    ctx = OProjAllReduce.create(tp_cpu_group, tp_device_group)
    if ctx is None:
        raise RuntimeError("A3 o_proj_allreduce is unavailable")
    try:
        weight = torch.ones((64, 256), dtype=torch.int8, device="npu")
        packed = pack_o_proj_weight(weight)
        x = torch.ones((1, 64), dtype=torch.bfloat16, device="npu")
        scale = torch.ones(1, dtype=torch.float32, device="npu")
        offset = torch.zeros_like(scale)
        deq_scale = torch.ones(256, dtype=torch.float32, device="npu")
        quant_bias = torch.zeros(256, dtype=torch.int32, device="npu")
        args = (x, packed, scale, offset, deq_scale, quant_bias, False, ctx)
        out = o_proj_allreduce(*args)
        ref = o_proj_allreduce(*args, impl="torch_native")
        torch.testing.assert_close(out, ref)
    finally:
        ctx.close()
finally:
    dist.destroy_process_group()
```
