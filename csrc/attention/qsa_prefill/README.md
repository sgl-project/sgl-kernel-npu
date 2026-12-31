# D256 QSA prefill main attention (Ascend C)

Native CANN/ACLNN sources behind `sgl_kernel_npu.operators.attention.qsa_prefill`.
The public contract, parameter tables and hardware support matrix are in
[`docs/api/en/operators/attention/qsa_prefill.md`](../../../docs/api/en/operators/attention/qsa_prefill.md)
and its Chinese counterpart. This file documents the native implementation and
its build/validation workflow.

The native operators (`qsa_prefill_prepare` / `SglQsaPrefillPrepare`,
`qsa_prefill_runs` / `SglQsaPrefillRuns` and
`qsa_prefill_merge` / `SglQsaPrefillMerge`) are declared in `CMakeLists.txt` with
`EXECUTION_UNIT AICORE` and `SUPPORTED_ARCHS 2201`, covering the arch22 compute
units (`ascend910b` and `ascend910_93`). Measurements exist for A3 only, so the
API pages mark A2 unverified and arch35 unsupported. The `torch.ops.npu` entry
points are internal helpers of the `ascendc` implementation: pass only metadata
produced by that implementation, not hand-written run descriptors.

## Sources

| Path | Contents |
| --- | --- |
| `CMakeLists.txt` | CANN AI Core operator declarations for preparation, attention and tail merge. |
| `op_host/qsa_prefill_prepare_{def,infer,tiling}.cpp` | OpDef, shape/dtype inference and host tiling for `SglQsaPrefillPrepare`. |
| `op_host/qsa_prefill_runs_{def,infer,tiling}.cpp` | OpDef, shape/dtype inference and host tiling for `SglQsaPrefillRuns`. |
| `torch_adapter_prepare.cpp` | `torch.ops.npu.qsa_prefill_prepare` ACLNN adapter and padded-stride descriptor handling. |
| `torch_adapter_runs.cpp` | `torch.ops.npu.qsa_prefill_runs` ACLNN adapter and workspace lifecycle management. |
| `op_kernel/qsa_prefill_tiling.h` | Shared host/kernel tiling structs for both operators. |
| `op_kernel/qsa_prefill_prepare.cpp` | Expands selections and builds physical run descriptors per sharing group. |
| `op_kernel/qsa_prefill_runs.cpp` | Kernel entry; dispatches the policies in `policies.hpp`. |
| `op_kernel/qsa_prefill.hpp` | Task geometry, L1 residency and the pipeline across QK, softmax, PV and rescale. |
| `op_kernel/block_qk.hpp` | Selected-block QK with ND-to-NZ contiguous run copies and tile-bound descriptor guards. |
| `op_kernel/block_pv.hpp` | PV accumulation over the same runs with matching descriptor guards and NZ padding. |
| `op_kernel/rescale_o.hpp` | Online-softmax rescaling and FP32 base output with LSE. |

## Implementation notes

### Compact DMA path

For at least 256 rows with eight query heads per KV head, length at most
65536 and capacity below 2^28, a Triton pass verifies each four-token physical
mapping. The prepare kernel packs Q with two alternating buffers (or reuses the
original Q for full groups with a single KV head), builds a
16-bit membership bitmap and splits a group before adding a row that would
exceed 4096 distinct blocks. Each query contributes at most 512 blocks.
Repeated IDs and irregular mappings use explicit per-token slots for that
row. An empty selection emits a single empty row.

The internal descriptor width identifies the layout. The compact layout uses
2112 int32 words per query in each of two tensors. The first holds up to
1056 uint64 DMA commands or 2048 raw int32 slots per row. The second holds
4096 uint16 membership entries per row followed by a separate region of
64 int32 command counts per row. A group can use the space of all its rows.
The group leader stores the valid token count, row count, two words of
fully shared tile flags and a compact/raw flag. Unused entries are ignored.

`compact_prepare.hpp` coalesces adjacent slots and batches repeated runs.
`compact_runs.hpp` prefetches K, caches the checked commands for V and keeps
the FP32 accumulator in local memory. Fully shared tiles skip masking.
The QK and PV matrix tiles use 64 rows. The optional Ascend C merge kernel
reuses the same three tail tokens across four queries when the prefix is
nonnegative and aligned to four tokens. Other prefixes use the Triton merge.

### General path

1. Compare **all 512 selected blocks**, including interior entries, ordering,
   padding and duplicates. Prefer exact 16/8/4/2/1 query groups for
   linear selections and identical halves. For a full group with partial
   overlap, prepare up to 1024 distinct blocks from at most 131072 tokens.
   The leader's sharing flag is 2 for a union. Two descriptor rows store
   up to 4096 slots and runs. A third slot row stores a 16-bit membership
   mask per retained token, applied to the scaled scores before softmax.
   A repeated valid block within one query, a row without any valid slot
   or an oversized union falls back to exact grouping. Packing, native task geometry and the tail merge use the
   actual local Q/KV counts; Q/K/V are not duplicated to emulate 16/2. Each
   original query keeps its independent causal tail.
2. Pack Q with one contiguous 256-element copy per head row. Addressing a
   whole 8192-element tile through a computed `(row * H + head) * 256 + dim`
   index instead compiles to an element-wise gather, which dominates runtime,
   cannot be captured in an NPU graph, and leaves the vector cores in a state
   that deadlocks the following cross-core kernel when launches are queued.
3. Prepare physical run descriptors once per actual sharing group. Verify every
   request-table slot before using a contiguous-copy fast path; fragmented,
   invalid and repeated slots preserve their original semantics.
4. Load contiguous runs into L1 with ND-to-NZ copies. Reuse the group's Q in
   L1; use D256 cube tiles with 32-row L0 subdivisions. Both QK and PV guard
   against malformed zero/out-of-tile runs or out-of-range slots by filling
   remaining tile entries from valid slot 0 so MMAD never reads uninitialized
   L1 tiles.
5. Keep base attention output and LSE in FP32 for the tail merge, then produce
   the final BF16 output. This is not bitwise equivalent to other attention
   implementations.
6. Keep `PRE_LAUNCH=2` with three GM workspace stages and the existing CrossCore
   pipeline.
7. All operators launch through CANN's generated ACLNN interfaces via
   `OpCommand::RunOpApi`. The launch callbacks capture tensors and ACL
   descriptors to keep them alive through command submission.

The QSA policies are distinct specializations of shared attention
infrastructure in `csrc/attention/sparse_attention_score/op_kernel`, so the
existing sparse-attention kernel's layout and arithmetic are unchanged.

## Build and validation

Build a wheel from the repository root in an initialized CANN environment:

```bash
python3 setup.py --arch-version 2201 --ops qsa_prefill_prepare,qsa_prefill_runs,qsa_prefill_merge --artifact wheel --without-third-party
python3 -m pip install --force-reinstall --no-deps output/sgl_kernel_npu-*.whl

python3 -m pytest tests/python/operators/attention/test_qsa_prefill.py \
  --skip-acc-check=false --enable-perf=false -v -rs
python3 -m pytest tests/python/operators/attention/test_qsa_prefill.py \
  -m "" --skip-acc-check=false --enable-perf=false -v -rs
python3 -m pytest tests/python/operators/attention/test_qsa_prefill.py -k 4621 -v
```
