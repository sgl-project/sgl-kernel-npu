# o_proj_allreduce

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `ascendc` | Supported | Unsupported |
| `torch_native` | Supported | Unsupported |

Both backends support **A3 only** within arch22. Use 2, 4, 8 or 16 TP ranks on one host with direct HCCS access between communicating peers. Install an arch 2201 wheel built with `o_proj_allreduce` and HCCL channel support. See the [build and verification instructions](../../../../../csrc/attention/o_proj_allreduce/README.md).

## Signature

The default `impl="auto"` selects `ascendc`.

```python
import torch

from sgl_kernel_npu.operators.attention import (
    OProjAllReduce,
    o_proj_allreduce,
    pack_o_proj_weight,
)


def o_proj_allreduce(
    x: torch.Tensor,
    packed: torch.Tensor,
    scale: torch.Tensor,
    offset: torch.Tensor,
    deq_scale: torch.Tensor,
    quant_bias: torch.Tensor,
    dynamic: bool,
    ctx: OProjAllReduce,
    *,
    impl: str = "auto",
) -> torch.Tensor: ...
```

## Description

Before packing, call `OProjAllReduce.max_batch_size(weight, world_size)` with the local INT8 weight and TP group size. It returns the maximum row count after graph padding, or zero for an unsupported weight or group size. Device and HCCL availability are checked separately by `create`.

Each rank computes a local W8A8 attention output projection. The operator sums these projections across the TP group. Do not apply a second AllReduce.

The `ascendc` backend quantizes BF16 activations in FP32. `round_even` rounds to the nearest integer, breaking ties toward the even integer.

- **Static** (`dynamic=False`). Use `q = round_even(clamp(x * scale + offset, -128, 127))`. Here `scale` is the reciprocal activation scale.
- **Dynamic** (`dynamic=True`). For each local row, set `peak = max(abs(x))` and `token_scale = peak / 127`. Use `q = round_even(clamp(x * (127 / peak), -127, 127))`. A zero row produces zeros for both `q` and `token_scale`.
- **Prepared INT8 input** bypasses quantization in both modes. Dynamic mode takes `token_scale` from `scale`.

The kernel accumulates `q @ weight` in INT32. In static mode, only rank 0 adds `quant_bias` before dequantization. It multiplies each column by `deq_scale` in FP32 and, in dynamic mode, each row by `token_scale`. It rounds the local projection to BF16 before reduction.

## Parameters and return value

All tensors must be on the current NPU. Provide contiguous, 32-byte aligned storage for `packed`, `deq_scale` and `quant_bias`.

| Argument | Contract |
| --- | --- |
| `x` | BF16 or prepared INT8 `[M, K]` with `1 ≤ M ≤ 8` after graph padding. INT8 input skips activation quantization. |
| `packed` | Flat INT8 tensor from calling `pack_o_proj_weight(weight)` once on the local weight `[K, N]`. K must be a positive multiple of 64 up to 2048. N must be a positive multiple of 256 up to 6144. |
| `scale`, `offset` | Static BF16 input uses one FP32 reciprocal activation scale and one FP32 offset. Dynamic INT8 input requires FP32 token scales `[M]`. Supply a one-element FP32 tensor for each unused argument. |
| `deq_scale` | FP32 `[N]` dequantization scales in static mode or per-channel weight scales in dynamic mode. |
| `quant_bias` | INT32 `[N]` correction applied only on rank 0 in static mode. |
| `dynamic` | Boolean. Use `False` for static quantization or `True` for per-token dynamic quantization. |
| `ctx` | `OProjAllReduce` context created with `OProjAllReduce.create(tp_cpu_group, tp_device_group)` on every rank after device selection. Both groups must contain the same ranks in the same order. If creation returns `None`, use the ordinary TP path on all ranks. |
| `impl` | Keyword-only string. One of `"auto"` (default), `"ascendc"` or `"torch_native"`. |

| Return value | Type and shape | Description |
| --- | --- | --- |
| `out` | BF16 `torch.Tensor` of shape `[M, N]` | TP sum on the current NPU of each rank. |

Submit calls on one stream per rank, with identical order, shapes, quantization modes and backends across ranks. Call `ctx.reset_stream()` before graph capture on a different stream. Release all graphs using the context, then call `ctx.close()` collectively before destroying the process groups. Propagate any errors after a collective starts.

## ascendc backend

The ACLNN entry launches one AscendC kernel for activation quantization, projection and butterfly AllReduce. Each round exchanges BF16 values through the shared HCCL window, adds them in FP32 and rounds the sum back to BF16 before the next exchange.

## torch_native backend

This reference backend unpacks the weight and uses `npu_quantize` or `npu_dynamic_quant` for BF16 input. It calls `npu_quant_matmul` followed by `dist.all_reduce` on the TP device group. Static BF16 input uses BF16 scale and offset, and dynamic matmul uses BF16 weight scales. These conversions and the collective's reduction order can cause small differences from `ascendc`.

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
