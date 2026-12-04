# Fused DCP Q gather and output reduction

## Hardware support

| Implementation | arch22 (A2) | arch22 (A3) | arch35 (A5) |
| --- | --- | --- | --- |
| `ascendc` | Unverified | Unverified | Unsupported |
| `torch_native` | Unverified | Unverified | Unverified |

The native extension is optional and requires Ascend SHMEM. All peers must be on one host with SHMEM peer access. The packaged implementation still requires device validation.

## Signatures

```python
from sgl_kernel_npu.operators.attention import (
    DcpShmemContext, dcp_shmem_gather_q, dcp_shmem_output_reduce,
)

DcpShmemContext(rank, world_size, address, capacity, process_group=None)
dcp_shmem_gather_q(q_nope, q_rope, context, *, impl="auto")
dcp_shmem_output_reduce(output, maxima, sums, context, *, impl="auto")
```

## AscendC backend

`auto` selects `ascendc` on arch22. It launches the fused Q/output kernels from the optional SHMEM extension.

## Torch native backend

`torch_native` is an independent distributed PyTorch reference. `process_group` is used only by that reference and defaults to the default Torch process group.

## Context and execution contract

`rank` is the zero-based DCP rank; `world_size` is 2 or 4. Every peer supplies the same bootstrap `address`, such as `tcp://127.0.0.1:32780`, and the same positive `capacity`. Capacity controls scratch chunk size, not maximum query count: runtime `N` may be zero or exceed capacity.

Call `context.initialize()` collectively on the selected NPU before graph capture. One initialized native context is supported per process. Buffers and per-block epochs have stable device addresses. All peers must execute the same operations, query counts and call order, including graph replay. Different streams require caller-provided dependencies; the caller must retain tensors or record their stream use. Concurrent unordered calls on the same context are unsupported.

Call `context.close()` on every peer after use. It synchronizes the local NPU and releases SHMEM resources. No destructor performs collective cleanup. The reference uses a matching Torch process group without initializing SHMEM.

## Q gather

| Parameter | Shape and constraints |
| --- | --- |
| `q_nope` | BF16 NPU tensor `[N,16,512]`. |
| `q_rope` | BF16 NPU tensor `[N,16,64]`, same N and device. |
| strides | Inner stride 1; first two strides are multiples of 16 elements; base addresses are 32-byte aligned. Packed and head-major views satisfying these constraints are accepted. |
| result | Two contiguous BF16 tensors `[N,16*world_size,512]` and `[N,16*world_size,64]`. Heads are concatenated in DCP-rank order. |

The native kernel writes Q to every peer's symmetric buffer in the final SFA head layout, synchronizes, then copies from that buffer into the output tensors. Q is still gathered across peers; the local symmetric-buffer-to-output copy remains. Projection weights are unaffected.

## Output exchange and weighted reduction

| Parameter | Shape and constraints |
| --- | --- |
| `output` | Contiguous BF16 NPU tensor `[N,16*world_size,512]`. Each peer supplies its partial attention output. |
| `maxima`, `sums` | Contiguous FP32 NPU tensors `[N,16*world_size]`, containing that peer's SFA softmax maximum and exponential sum. |
| result | Contiguous BF16 tensor `[N,16,512]` for the calling rank's head slice. |

For source peer `p`, let `lse_p = maxima_p + log(sums_p)`. The result is the sum of partial outputs weighted by `softmax(lse, dim=peers)`, accumulated in FP32 and rounded to BF16. This is the existing distributed attention merge formula. A peer with zero sum contributes zero weight when another peer has finite LSE. An all-empty head may produce NaN; finite output requires at least one valid source per head.

One native launch sends the owner's output slices and statistics, synchronizes peers, computes weights and merges. Send and merge are sequential phases separated by synchronization; fusion alone does not imply communication/computation overlap.

## Build and test

Source the CANN and installed SHMEM environments first. Pass the directory containing `include/`, `src/` and `lib/libshmem.so`:

```bash
python3 setup.py --arch-version 2201 \
  --without-third-party \
  --dcp-shmem-root "$SHMEM_HOME_PATH/shmem"
pip install output/sgl_kernel_npu-*.whl
```

The wheel includes `libsgl_dcp_shmem.so`; SHMEM itself remains an external runtime dependency available through its environment. Without the build option, the standard wheel build is unchanged.

The stateful collective tests require multiple workers. Run separately for 2 and 4 peers; do not pass a shared `--npu-device` or use pytest-xdist:

```bash
torchrun --standalone --nproc-per-node=4 -m pytest \
  tests/python/operators/attention/test_dcp_shmem.py -q -m "" --enable-perf=false
```

For per-rank profiler output, use `--enable-perf=true`; profiles have unique run directories. A shared `--csv-path` is unsupported across workers; use a separate path for each rank.

## Example

After installing the extension, run this on one host with `torchrun --standalone --nproc-per-node=4 example.py`. All workers must use the same free bootstrap port.

```python
import os
import torch
import torch_npu
from sgl_kernel_npu.operators.attention import DcpShmemContext, dcp_shmem_gather_q

rank = int(os.environ["LOCAL_RANK"])
torch.npu.set_device(rank)
context = DcpShmemContext(rank, 4, "tcp://127.0.0.1:32780", capacity=32).initialize()
q = torch.randn(4, 16, 512, dtype=torch.bfloat16, device="npu")
rope = torch.randn(4, 16, 64, dtype=torch.bfloat16, device="npu")
gathered_q, gathered_rope = dcp_shmem_gather_q(q, rope, context, impl="ascendc")
context.close()
```
