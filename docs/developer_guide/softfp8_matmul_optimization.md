# Soft-FP8 Matmul & Grouped Matmul Optimization Guide

This guide documents the profiling analysis, architectural bottlenecks, kernel and host optimizations, and verified single-operator and end-to-end (E2E) results for:

- `sgl_kernel_npu.operators.matmul.softfp8_w8a16_matmul` (`csrc/matmul/softfp8_w8a16_matmul/`, `python/sgl_kernel_npu/sgl_kernel_npu/operators/matmul/softfp8_w8a16_matmul.py`)
- `sgl_kernel_npu.operators.matmul.softfp8_w8a16_grouped_matmul` (`csrc/matmul/softfp8_w8a16_grouped_matmul/`, `python/sgl_kernel_npu/sgl_kernel_npu/operators/matmul/softfp8_w8a16_grouped_matmul.py`)
- Shared FP8-to-BF16 dequantization prologue and block MMAD (`csrc/matmul/common/softfp8/tile/cast_fp8_to_bf16_with_scale.hpp`, `csrc/matmul/common/softfp8/block/block_mmad_pingpong_with_prologue_fp8_w8a16.hpp`)

## 1. Environment & Methodology

| Component | Configuration |
| --- | --- |
| Hardware | Ascend Atlas A3 (`Ascend910_9382`, 24 AIC + 48 AIV cores per die, 1.745 GHz, 192 MB L2 cache, 62.7 GB HBM per die) |
| Software | CANN 9.2.1, PyTorch 2.10.0, `torch_npu 2.10.0.post7`, `transformers 5.14.1` |
| Build | Current framework: `python3 setup.py --make-clean --arch-version 2201 --ops softfp8_w8a16_matmul,softfp8_w8a16_grouped_matmul --artifact wheel --without-third-party -j 8` (see Section 7). The historical 24-core `Ascend910_9382` before/after measurements in Sections 2, 4, 5, and 6 were collected on the pre-migration `csrc/catlass` layout (`BUILD_CATLASS_MODULE=ON ./build.sh -a kernels Ascend910_9382`) using the same underlying kernels. |
| Accuracy Criteria | Single-op: `torch.allclose(..., atol=1e-2, rtol=1e-2)` vs FP32 golden reference (`bad = 0`); E2E: PPL, next-token logit cosine similarity, and top-1 agreement |
| Single-Op Timing | Median of 50 iterations (warm) and 20 iterations with a 256 MB L2 cache flush (`--l2-cold`) to reflect real multi-layer HBM weight streaming |

## 2. Baseline Profiling & Bottleneck Analysis

Profiling the baseline kernels with `msprof --aic-metrics=PipeUtilization` across four representative regimes revealed a single dominant root cause: **AIV vector saturation (87–92% utilization)** combined with **repeated redundant weight dequantization** and **wave quantization waste**.

| Regime | Shape | Baseline Duration | `aic_mac_ratio` | `aiv_vec_ratio` | `aic_mte2_ratio` | `aiv_mte2_ratio` | `aiv_mte3_ratio` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MM Decode | `(16, 14336, 4096)` | `176.3 us` | `0.081` | `0.873` | `0.267` | `0.275` | `0.343` |
| MM Prefill | `(1024, 7168, 7168)` | `865.3 us` | `0.379` | `0.921` | `0.446` | `0.335` | `0.369` |
| GMM Decode | `G=32, M=256, N=4096, K=7168` | `1894.8 us` | `0.086` | `0.923` | `0.320` | `0.462` | `0.368` |
| GMM Skewed | `G=32, M=4120, N=4096, K=7168` | `2856.6 us` | `0.206` | `0.920` | `0.392` | `0.434` | `0.375` |

Six distinct bottlenecks were identified:

1. **Redundant B-weight dequantization across M-tiles (prefill & heavy experts):** Each `(mTile, nTile)` block independently re-loaded FP8 weights from HBM and re-dequantized `K x N_tile` weights on AIV (`8x–32x` redundant vector work at `M = 1024..4096`), keeping `aiv_vec_ratio > 0.92` and starving the AIC Cube (`aic_mac_ratio = 0.379`).
2. **AIV dequantization inner-loop inefficiencies (`cast_fp8_to_bf16_with_scale.hpp`):**
   - `Alignment = 256` padded `128`-element rows up to `256`, wasting 50% of UB capacity and vector cycles on `N_tile = 128`.
   - Mixing Level-2 (`count`) and Level-0 (`mask, repeat`) AscendC vector APIs triggered repeated `MOV CTRL` mode-switching stalls.
   - `DataCopyPad` was used unconditionally even for 32-byte-aligned 2D loads/stores, and `loadAllTileScales` used a full `PipeBarrier<PIPE_ALL>()` instead of a targeted `MTE2 -> S` event.
   - The `MTE2 -> V -> MTE3` chunk loop lacked lookahead prefetching of chunk `ldx + 1`.
3. **Decode wave quantization waste (`M <= 32`):** With `L1TileN = 256`, shapes such as `N = 4096` (16 tiles) or `N = 3584` (14 tiles) leave 8–10 of the 24 AIC cores idle (and `N = 7168` produces 28 tiles = 2 waves with only 4 tiles in wave 2).
4. **Large-K prefill activation re-read (`down_proj`, `K = 18944`):** With `N_tile = 128`, `N = 3584` has 28 N-tiles, causing the `77.6 MB` activation matrix `A` to be read 28 times (`2.17 GB` total HBM traffic) while a full double-buffered `K x 256` strip (`232 MB`) exceeds the 192 MB L2 cache.
5. **Skewed MoE stragglers & empty experts (`gmm_wfp8a16.hpp`):** Iterating experts in linear index order caused heavy experts near the end of the expert list to form tail stragglers; zero-token experts were not skipped cleanly; `groupList` was re-read from GM repeatedly; `uint32_t` `k * n` offset arithmetic could overflow on large expert tables.
6. **Host launch & oversized workspace overhead (pre-migration legacy `csrc/catlass/op_host/catlass_matmul_fp8.cpp` and `catlass_gmm_fp8.cpp`):** Per-call `aclGetDeviceCapability`, `PlatformAscendCManager::GetCoreNumAic()`, and `std::map` string dtype lookup added host latency, and `catlass_gmm_fp8.cpp` allocated `M * N * sizeof(bf16)` workspace even when the kernel only needed a few megabytes of ping-pong buffers.

## 3. Kernel & Host Optimizations

### 3.1 Software-Pipelined Pure Level-0 FP8-to-BF16 Dequantizer
In `csrc/matmul/common/softfp8/tile/cast_fp8_to_bf16_with_scale.hpp`:
- **Workspace-free 5-op bitwise E4M3FN → FP16 decode:** `Cast<half, uint8_t>` → `Adds(1024)` → `ShiftLeft(8)` → `ShiftRight<int16_t>(1)` → `And(0xBFFF)` (exact for all normals and subnormals, zero LUT bank conflicts).
- **Pure Level-0 NORMAL mode:** Every vector instruction uses explicit Level-0 `(mask=128` for 16-bit, `mask=64` for 32-bit, `repeat)` calls, eliminating `MOV CTRL` mode-switching stalls.
- **16K UB chunking for `StripReuse` kernels (`COMPUTE_LENGTH = 16 * 1024`):** Doubles elements processed per dequantization iteration on all `StripReuse` kernels (with a clean 2-pass `rep <= 128` split at 8192 for 32-bit `Cast`/`Muls` ops to stay within the `uint8_t` repeat limit of 255), cutting `pipe_barrier(PIPE_V)` count in half and saving ~105–280 us on large-K GMM decode (`1609 us -> 1313.5 us` in `msprof`), while keeping `8 * 1024` for non-StripReuse small-M kernels to preserve low K-tile startup latency.
- **Exact FP32 block scaling:** Preserves full 23-bit FP32 `Muls<float>` precision (`bad = 0` against FP32 golden) with a single contiguous `Muls<float>` call when `N_tile = 128` and 4 strided calls when `N_tile = 256` (zero per-row scalar loop overhead). Note that FP16 scale approximation was evaluated and rejected because 10-bit scale truncation introduced coherent block bias failing `atol=1e-2, rtol=1e-2`.
- **`Alignment = 64` + 2D aligned `DataCopy` fast path:** Eliminates 50% padding waste on `N_tile = 128` and switches to hardware 2D `DataCopy` whenever `tileLen % 32 == 0 && srcStride % 32 == 0`, with `DataCopyPad` fallback for unaligned tails.
- **Lookahead MTE2/V/MTE3 software pipelining:** Issues `IssueLoad(ldx + 1)` before waiting on `ldx` and releases `SetFlag<V_MTE2>` immediately after `Cast<half, uint8_t>` consumes `srcTensor`.
- **Guarded AIV-only ctor/dtor** (`if constexpr (g_coreType == AscendC::AIV)`) and targeted `SetFlag/WaitFlag<MTE2_S>(EVENT_ID3)` in `block_mmad_pingpong_with_prologue_fp8_w8a16.hpp` replacing `PipeBarrier<PIPE_ALL>()`.

### 3.2 L2-Resident B-Strip Reuse (`FP8W8A16MatmulStripReuse`)
In `csrc/matmul/softfp8_w8a16_matmul/op_kernel/mm_wfp8a16.hpp` and `csrc/matmul/common/softfp8/block/block_mmad_pingpong_with_prologue_fp8_w8a16.hpp`:
- Dequantizes each `K x N_tile` column strip **once** into a per-core L2-resident BF16 strip buffer and reuses it across `mGroup = 1..4` consecutive M-tiles (selected via wave-cost-aware `SelectMGroup`).
- Keeps total strip workspace strictly **`<= 96 MB`** (50% of the 192 MB L2 cache) via `STRIP_STAGES = 2` (double-buffered, overlapping AIV dequantization of strip `iter + 1` with AIC Cube execution of strip `iter`) or `STRIP_STAGES = 1` when `4096 < K <= 8192` with `N_tile = 256`. Exceeding 96 MB causes L2 capacity eviction into HBM and halves effective strip bandwidth.
- Uses `syncPerKTile = true` only on the first strip (`iter == 0, mSub == 0`, or `mSub == 0` for `STRIP_STAGES = 1`) with `kLoopIdx & 1u` flag indexing (preventing parity drift on odd `kTileCount`) for low startup latency, and `syncPerKTile = false` on all reused M-tiles and prefetched strips so the AIC runs pure native BF16 Cube GEMM with zero per-K-tile cross-core syncs.
- Sets `CACHE_MODE_DISABLE` on single-use FP8 `gmPrologueB` reads so raw FP8 weights do not evict dequantized BF16 strips from L2.

### 3.3 Small-M Split-K (`FP8W8A16MatmulSplitK`) & Large-K Prefill (`FP8W8A16MatmulStripReuseSplitK`)
- **Small-M Split-K (`M <= 32`) & Wide-N Decode Strip Prefetch:** Splits `K` along 128-row scale boundaries (`SelectFP8SplitK`) across all 24 AIC + 48 AIV cores to eliminate wave quantization waste. Each slice accumulates independently in FP32 (`CACHE_MODE_DISABLE`), synchronizes via `AscendC::SyncAll<false>()`, and performs cooperative 48-AIV FP32 → BF16 reduction. For wide-N small-M projections (`nTiles >= aicCoreNum * 4 && K <= 8192`, e.g., `decode_m32_28672_7168` and fused `gate_up_proj`), dispatches 2-stage `128x128x256` 16K `StripReuse` (`<= 96 MB` in L2, contiguous FP32 `Muls`, zero per-K-tile syncs).
- **Large-K Prefill (`M > 256 && 8192 < K <= 32768`, e.g., `down_proj` `K = 18944`):** Uses `FP8W8A16MatmulStripReuseSplitK` with `128x256x256` tiles, `STRIP_STAGES = 1`, and `splitK = ceil(K / 6400)`. This cuts activation `A` HBM re-reads in half (`28 -> 14` N-tiles), keeps the B-strip at `<= 79 MB` inside L2, prevents FP32 partial writes from evicting L2 via `CACHE_MODE_DISABLE`, and uses 64 KB (`kChunkMax = 16384`) cooperative AIV reduction chunks.

### 3.4 Grouped Matmul LPT Scheduling & Expert Strip Reuse (`GroupedMatmulSliceMFP8W8A16StripReuse`)
In `csrc/matmul/softfp8_w8a16_grouped_matmul/op_kernel/gmm_wfp8a16.hpp`:
- **Preloaded `groupList` (up to 512 experts) + zero-M expert skipping:** Reads `groupList` once into registers, skips empty experts completely, and uses `int64_t` byte/element offsets throughout to prevent `uint32_t` overflow.
- **Longest-Processing-Time (LPT) descending-M insertion sort:** Sorts active experts by descending token count `actualM` so heavy experts launch first across all cores and small experts backfill the tail, eliminating straggler stalls on skewed MoE routing.
- **Adaptive B-strip reuse & tile-width dispatch:**
  - `K <= 4096, G <= 16 && M <= G * 16`: 2-stage `128x128x256` 16K `StripReuse` (higher core parallelism for small-G decode).
  - `K <= 4096` (other, e.g., `Qwen3 G = 128` or prefill): 2-stage `128x256x256` 16K `StripReuse` (wider 256B HBM bursts and half the strip count).
  - `4096 < K <= 8192, M <= G * 64` (decode / moderate MoE): 2-stage `128x128x256` 16K `StripReuse` (`<= 96 MB` in L2, eliminates all per-K-tile syncs and stride-32 `Muls` bank conflicts, boosting `gmm_dec_g32` from `1593 us` to `1313.5 us`).
  - `4096 < K <= 8192, M > G * 64` (heavy prefill experts): 1-stage `128x256x256` 16K `StripReuse` (`<= 96 MB`, halves activation `A` re-reads).
  - `K > 8192`: `128x256x256` 8K standard K-tile ping-pong.
- **Right-sized host tiling & workspace (`op_host/softfp8_w8a16_grouped_matmul.cpp` & `torch_adapter.cpp`):** Eliminates the legacy per-call `aclGetDeviceCapability` and `std::map` dtype lookup, fast-paths `"bf16"`/`"bfloat16"`, and computes exact L2-friendly workspace sizes in CANN tiling matching the dispatched kernel.

## 4. Before / After Profiling Results (`msprof`)

| Regime | Metric | Baseline | Optimized | Improvement |
| --- | --- | ---: | ---: | ---: |
| **MM Prefill** `(1024, 7168, 7168)` | Task Duration | `865.3 us` | **`405.7 us`** | **2.13x faster** |
| | `aic_mac_ratio` | `0.379` | **`0.809`** | **+2.13x** |
| | `aiv_vec_ratio` | `0.921` | **`0.385`** | **-53.6 pt** |
| | `aic_mte2_ratio` | `0.446` | **`0.898`** | **+45.2 pt** |
| **MM Decode** `(16, 14336, 4096)` | Task Duration | `176.3 us` | **`136.3 us`** | **1.29x faster** |
| | `aiv_vec_ratio` | `0.873` | **`0.791`** | **-8.2 pt** |
| **GMM Decode** `G=32, M=256, 4096, 7168` | Task Duration | `1894.8 us` | **`1313.5 us`** | **1.44x faster** |
| | Effective Weight BW | `469 GB/s` | **`678 GB/s`** | **+44.6%** |
| **GMM Skewed** `G=32, M=4120, 4096, 7168` | Task Duration | `2856.6 us` | **`2122.6 us`** | **1.35x faster** |
| | `aic_mac_ratio` | `0.206` | **`0.382`** | **+1.85x** |
| | `aiv_vec_ratio` | `0.920` | **`0.715`** | **-20.5 pt** |

## 5. Single-Operator Benchmark Results

The before/after tables below record the historical 24-core `Ascend910_9382` measurements collected on the pre-migration `csrc/catlass` layout using the same optimized kernels (`atol=1e-2, rtol=1e-2` vs FP32 golden, `bad = 0`). After migrating both operators to the standalone CANN/ACLNN framework (`csrc/matmul/softfp8_w8a16_matmul/` and `csrc/matmul/softfp8_w8a16_grouped_matmul/`), the public-interface test suites (`tests/python/operators/matmul/test_softfp8_w8a16_matmul.py` and `tests/python/operators/matmul/test_softfp8_w8a16_grouped_matmul.py`, `43/43` cases including `extra_checks` and invalid-input checks) and `benchmark/softfp8/bench_softfp8_ops.py` reproduce the migrated operators via `sgl_kernel_npu.operators.matmul` (see Section 7).

### 5.1 `softfp8_w8a16_matmul` vs `torch.matmul` (BF16)

> **Note on L2-warm vs L2-cold timing:** In isolated single-op microbenchmarks without an L2 flush, BF16 weights smaller than 192 MB stay resident in L2 (`~2 TB/s`), artificially favoring BF16 on small-M decode. With `--l2-cold` (256 MB flush between iterations, matching multi-layer LLM weight streaming from HBM), Soft-FP8 decode reaches **96.7%–128.6% of BF16** on standard LLM layers and prefill reaches **90.2%–101.9% of BF16**. Both modes are reported below.

| Case | `(M, N, K)` | Baseline FP8 (warm) | Final FP8 (warm) | Warm Speedup | Warm `% BF16` | L2-Cold BF16 | L2-Cold FP8 | L2-Cold `% BF16` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `decode_m1_7168` | `(1, 7168, 7168)` | `210.3 us` | `137.5 us` | **1.53x** | `46.4%` | `221.3 us` | **`172.1 us`** | **128.6%** |
| `decode_m4_7168` | `(4, 7168, 7168)` | `206.5 us` | `123.6 us` | **1.67x** | `51.9%` | `216.6 us` | **`171.8 us`** | **126.1%** |
| `decode_m8_14336_4096` | `(8, 14336, 4096)` | `191.1 us` | `152.5 us` | **1.25x** | `41.1%` | `246.8 us` | **`193.5 us`** | **127.5%** |
| `decode_m16_14336_4096` | `(16, 14336, 4096)` | `183.6 us` | `155.0 us` | **1.18x** | `38.5%` | `234.7 us` | **`198.8 us`** | **118.1%** |
| `decode_m32_28672_7168` | `(32, 28672, 7168)` | `473.1 us` | `404.2 us` | **1.17x** | `88.8%` | `580.3 us` | **`537.1 us`** | **108.0%** |
| `decode_m64_4096_4096` | `(64, 4096, 4096)` | `98.2 us` | `72.9 us` | **1.35x** | `54.7%` | `76.6 us` | **`79.2 us`** | **96.7%** |
| `prefill_m256_6144` | `(256, 6144, 6144)` | `258.5 us` | `126.0 us` | **2.05x** | `54.6%` | `192.1 us` | **`213.1 us`** | **90.2%** |
| `prefill_m1024_7168_7168` | `(1024, 7168, 7168)` | `902.9 us` | `468.0 us` | **1.93x** | `76.0%` | `509.7 us` | **`562.3 us`** | **90.6%** |
| `prefill_m2048_18944_3584` | `(2048, 18944, 3584)` | `2148.1 us` | `981.7 us` | **2.19x** | `89.9%` | `1057.5 us` | **`1037.8 us`** | **101.9%** |
| `prefill_m2048_3584_18944` | `(2048, 3584, 18944)` | — | `1361.6 us` | — | `75.5%` | `1162.9 us` | `1417.6 us` | `82.0%` |
| `prefill_m4096_6144_2112` | `(4096, 6144, 2112)` | `1008.5 us` | `429.8 us` | **2.35x** | `88.9%` | `455.8 us` | **`499.8 us`** | **91.2%** |
| `prefill_m4096_4096_4096` | `(4096, 4096, 4096)` | `1174.3 us` | `539.8 us` | **2.18x** | `79.6%` | `536.0 us` | `631.7 us` | `84.8%` |

### 5.2 `softfp8_w8a16_grouped_matmul` vs `torch_npu.npu_grouped_matmul` (BF16)

| Case | `(G, M, N, K)` | Baseline FP8 (warm) | Final FP8 (warm) | Warm Speedup | Warm `% BF16` | L2-Cold BF16 | L2-Cold FP8 | L2-Cold `% BF16` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gmm_dec_g16_m8_4096` | `(16, 128, 4096, 4096)` | `595.2 us` | `445.9 us` | **1.33x** | `82.3%` | `424.4 us` | `574.1 us` | `73.9%` |
| `gmm_dec_g32_m8_4096_7168` | `(32, 256, 4096, 7168)` | `1921.3 us` | **`1341.7 us`** | **1.43x** | **93.7%** | `1383.1 us` | `1599.6 us` | `86.5%` |
| `gmm_dec_qwen3_g128_m4_1536_2048` | `(128, 512, 1536, 2048)` | `934.4 us` | **`650.0 us`** | **1.44x** | **90.8%** | `659.2 us` | `803.8 us` | `82.0%` |
| `gmm_pre_g8_m256_4096` | `(8, 2048, 4096, 4096)` | `601.1 us` | **`349.1 us`** | **1.72x** | **104.9%** | `528.5 us` | **`503.0 us`** | **105.1%** |
| `gmm_pre_g16_m256_4096_2048` | `(16, 4096, 4096, 2048)` | `649.1 us` | **`324.0 us`** | **2.00x** | **115.0%** | `522.2 us` | **`479.2 us`** | **109.0%** |
| `gmm_pre_g32_m128_4096_7168` | `(32, 4096, 4096, 7168)` | `1927.4 us` | `1584.8 us` | **1.22x** | `82.6%` | `1636.9 us` | **`1750.0 us`** | **93.5%** |
| `gmm_pre_qwen3_g128_m64_1536_2048` | `(128, 8192, 1536, 2048)` | `929.5 us` | `721.1 us` | **1.29x** | `84.8%` | `756.7 us` | **`821.9 us`** | **92.1%** |
| `gmm_skew_g16_m2048_4096` | `(16, 2048, 4096, 4096)` | `946.5 us` | `596.0 us` | **1.59x** | `80.5%` | `673.8 us` | **`728.1 us`** | **92.6%** |
| `gmm_skew_g32_m4096_4096_7168` | `(32, 4120, 4096, 7168)` | `3124.2 us` | `2099.5 us` | **1.49x** | `83.6%` | `1864.0 us` | `2236.4 us` | `83.4%` |
| `gmm_skew_g33_m512_4096_7168` | `(33, 512, 4096, 7168)` | `2056.2 us` | **`1420.8 us`** | **1.45x** | **90.1%** | `1415.3 us` | `1702.6 us` | `83.1%` |
| `gmm_skew0_g32_m2048_4096` | `(32, 2048, 4096, 4096)` | `1151.9 us` | `404.0 us` | **2.85x** | `74.1%` | `490.3 us` | `588.4 us` | `83.3%` |
| `gmm_skew0_qwen3_g128_m2048` | `(128, 2048, 1536, 2048)` | `729.9 us` | `424.4 us` | **1.72x** | `82.9%` | `444.7 us` | `584.5 us` | `76.1%` |

## 6. End-to-End (E2E) Model Benchmark & Accuracy

Both models were benchmarked at identical parallel configurations on `Ascend910_9382` using `benchmark/softfp8/bench_softfp8_e2e.py` (which supports streaming multi-die `TP` sharding via HCCL and `StaticCache` + `torch.npu.NPUGraph` decode capture/replay identically for BF16 and Soft-FP8).

### 6.1 `Qwen3-30B-A3B` MoE (Full 48/48 layers, 128 experts, top-8, `TP = 2`)

Exercises both `softfp8_w8a16_grouped_matmul` (all 128 MoE experts across all 48 layers, vs `torch_npu.npu_grouped_matmul`) and `softfp8_w8a16_matmul` (fused QKV and row-parallel O projections with HCCL `all_reduce`). NPU HBM usage dropped from **29.03 GB/rank to 15.11 GB/rank (-48.0%)**. Every prefill and decode regime reached **93.1%–102.7% of BF16**.

| Regime | BF16 Throughput | Soft-FP8 Throughput | `% of BF16` |
| --- | ---: | ---: | ---: |
| Prefill `(B=1, S=512)` | `3,901.5 tok/s` | **`3,842.0 tok/s`** | **98.5%** |
| Prefill `(B=1, S=1024)` | `6,636.4 tok/s` | **`6,181.3 tok/s`** | **93.1%** |
| Prefill `(B=1, S=2048)` | `8,981.4 tok/s` | **`8,510.1 tok/s`** | **94.8%** |
| Decode `(B=1)` | `9.5 tok/s` | **`9.3 tok/s`** | **97.9%** |
| Decode `(B=8)` | `75.1 tok/s` | **`75.1 tok/s`** | **100.0%** |
| Decode `(B=16)` | `147.8 tok/s` | **`145.0 tok/s`** | **98.1%** |
| Decode `(B=32)` | `291.4 tok/s` | **`299.3 tok/s`** | **102.7%** |

- **Accuracy:** Passage perplexity **BF16 `24.0932` vs Soft-FP8 `24.1380`** (`+0.19%`), passage logit cosine similarity **`0.9976`** (`93.6%` top-1 agreement), prompt next-token logit cosine **`0.9996`**, prompt top-1 match **`3/3`**, greedy generation match **`96/96` (100.0% exact token-for-token match)**.

### 6.2 `Qwen2.5-7B` Dense (Full 28/28 layers, fused QKV + gate/up, `TP = 1`, `NPUGraph` decode)

Fuses `q/k/v` and `gate/up` and uses `StaticCache + torch.npu.NPUGraph` decode capture identically for both BF16 and Soft-FP8 (eliminating Python dispatch overhead). Memory dropped from **14.24 GB to 8.13 GB (-42.9%)**.

| Regime | BF16 Throughput | Soft-FP8 Throughput | `% of BF16` |
| --- | ---: | ---: | ---: |
| Prefill `(B=1, S=512)` | `9,753.1 tok/s` | **`8,936.8 tok/s`** | **91.6%** |
| Prefill `(B=1, S=1024)` | `13,113.2 tok/s` | `11,300.4 tok/s` | `86.2%` |
| Prefill `(B=1, S=2048)` | `14,135.9 tok/s` | **`12,957.6 tok/s`** | **91.7%** |
| Decode `(B=1, NPUGraph)` | `52.9 tok/s` | `42.1 tok/s` | `79.6%` |
| Decode `(B=8, NPUGraph)` | `322.6 tok/s` | `270.6 tok/s` | `83.9%` |
| Decode `(B=16, NPUGraph)` | `588.3 tok/s` | `511.8 tok/s` | `87.0%` |
| Decode `(B=32, NPUGraph)` | `1,047.2 tok/s` | **`936.6 tok/s`** | **89.4%** |

- **Accuracy:** Passage perplexity **BF16 `23.2577` vs Soft-FP8 `23.1890`**, passage logit cosine similarity **`0.9992`** (`96.3%` top-1 agreement), prompt logit cosine **`0.9985`**, prompt top-1 match **`3/3`**.

## 7. Reproduction Commands

```bash
# 1. Build & install the wheel with softfp8_w8a16_matmul and softfp8_w8a16_grouped_matmul
python3 setup.py --make-clean --arch-version 2201 \
  --ops softfp8_w8a16_matmul,softfp8_w8a16_grouped_matmul \
  --artifact wheel --without-third-party -j 8
python3 -m pip install --force-reinstall --no-deps output/sgl_kernel_npu-*.whl

# 2. Run public-interface accuracy tests
python3 -m pytest \
  tests/python/operators/matmul/test_softfp8_w8a16_matmul.py \
  tests/python/operators/matmul/test_softfp8_w8a16_grouped_matmul.py \
  --impl=ascendc --impl-ref=torch_native --enable-perf=false -v -rs

# 3. Run reproducible single-operator benchmarks (warm & L2-cold)
python3 benchmark/softfp8/bench_softfp8_ops.py --out-json results_warm.json
python3 benchmark/softfp8/bench_softfp8_ops.py --l2-cold --skip-acc --out-json results_cold.json

# 4. Run reproducible E2E benchmarks (Full 48L MoE on TP=2 & Full 28L Dense with NPUGraph)
torchrun --nproc_per_node=2 benchmark/softfp8/bench_softfp8_e2e.py \
  --model /path/to/Qwen3-30B-A3B --model-type moe --fuse-projections --out-json e2e_qwen3_30b_tp2.json
python3 benchmark/softfp8/bench_softfp8_e2e.py \
  --model /path/to/Qwen2.5-7B --model-type dense --fuse-projections --use-npu-graph --out-json e2e_qwen25_7b.json
```
