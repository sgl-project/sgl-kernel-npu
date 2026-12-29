# Packed Indexer cache

`indexer_quant_cache_packed_` fuses per-token dynamic quantization and a paged in-place cache update. It is an AICORE operator in the repository's standard CANN build. The original `indexer_quant_cache(cache, scale_cache, ...)` API remains separate.

## Build

From the repository root, use the existing setup entry point in a CANN environment.

```bash
python3 setup.py --arch-version 2201 --ops indexer_quant_cache_packed --without-third-party --artifact wheel -j 6
```

The command produces a **single-operator wheel** in `output/`. Use a clean environment for this wheel. Replacing the full package removes other compiled operators. The standard full wheel includes this operator through CMake discovery. Use architecture 3510 for Ascend 950. The target has no separate build script or private shared library. Avoid switching operator selections in an existing build tree without cleaning its intermediates.

## Interface

```python
from sgl_kernel_npu.operators.mem_cache import indexer_quant_cache_packed_

indexer_quant_cache_packed_(x, slots, cache, prefer_grouped=True)
```

The call returns None. The destination is the existing cache. PyTorch declares `Tensor(a!) cache` and ACLNN takes one mutable `cacheRef`. Entries outside the selected valid slots retain their bytes. The native entry is `torch.ops.npu.sgl_indexer_quant_cache_packed`. The legacy INT8 name `torch.ops.npu.sgl_indexer_quant_cache_int8` forwards to the same implementation.

| Device | Kernel | Per-token key | Scale | uint8 bytes per page | Max tile |
| --- | --- | --- | --- | ---: | ---: |
| Ascend 910_93 (A3) | op_kernel/arch22 | INT8 | FP16 | 16640 | 128 rows |
| Ascend 950 | op_kernel/arch35 | FP8 E4M3FN | FP32 | 16896 | 320 rows |

Inputs are contiguous BF16 x [T,128], INT32 slots [T], and uint8 cache [P,page_bytes] on the same supported device. Each page contains 128 keys and then their 128 scales. Use 32-byte aligned x and cache bases. Keep input and output storage disjoint. Supply unique valid slots. Out-of-range slots, including -1, are skipped. Graph replay requires stable addresses.

## Scheduling and implementation

- Host tiling uses the physical page width and platform family. The Torch adapter also checks the exact device name. The 2201 SDK target includes 910B and 910_93, but the tested INT8 interface requires 910_93.
- The default `prefer_grouped=False` preserves legacy tiling. With 40 AIV cores on A3, group alignment normally starts at 640 tokens. On Ascend 950 it starts at one page or more than two rows per core. True requests alignment from 32 tokens. At T=128 on A3 this chooses 4 cores of 32 rows in place of 32 cores of 4 rows. The hint only changes the host schedule. A captured graph keeps the chosen schedule.
- Both kernels check each full group of 32 slots for physical continuity within a single page. Any other group falls back to individual writes. FP8 policy 0 selects individual stores, 1 groups scale stores and 2 groups keys and scales. INT8 accepts only the default policy 2.
- CMake selects the operator via `sgl_register_operator`. The Host definition supplies shape inference and tiling, the kernel uses one TilingKey, and `torch_adapter.cpp` registers the in-place PyTorch schema and Meta implementation. No separate Python registration is needed.

## Tests

After installing a wheel matching the device, run from the repository root.

```bash
python3 -m pytest -q tests/python/operators/mem_cache/test_indexer_quant_cache_packed.py
(cd csrc/mem_cache && python3 -m indexer_quant_cache.arch22.check_int8)
g++ -std=c++17 -O2 csrc/mem_cache/indexer_quant_cache/test_tiling.cpp -o /tmp/test_indexer_tiling
/tmp/test_indexer_tiling
```

The A3 tests compare the full destination against dynamic INT8 quantization and independent CPU scatter, including untouched slots. The Ascend 950 [FP8 validation script](arch35/verify_iq8.py) and [benchmark](arch35/bench_iq8.py) require a full wheel with `indexer_quant_cache` and `scatter_nd_update_`.
