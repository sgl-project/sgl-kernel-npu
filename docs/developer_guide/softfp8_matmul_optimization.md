# Soft-FP8 Matmul & Grouped Matmul Optimization Guide

This guide documents the profiling analysis, architectural bottlenecks, kernel and host optimizations, and verified single-operator and end-to-end (E2E) results for:

- `torch.ops.npu.softfp8_w8a16_matmul` (`csrc/catlass/op_host/catlass_matmul_fp8.cpp`, `csrc/catlass/op_kernel/catlass_matmul_fp8_kernel.cpp`, `csrc/catlass/utils/gemm/kernel/mm_wfp8a16.hpp`)
- `torch.ops.npu.softfp8_w8a16_grouped_matmul` (`csrc/catlass/op_host/catlass_gmm_fp8.cpp`, `csrc/catlass/op_kernel/catlass_gmm_fp8_kernel.cpp`, `csrc/catlass/utils/gemm/kernel/gmm_wfp8a16.hpp`)
- Shared FP8-to-BF16 dequantization prologue and block MMAD (`csrc/catlass/utils/gemm/tile/cast_fp8_to_bf16_with_scale.hpp`, `csrc/catlass/utils/gemm/block/block_mmad_pingpong_with_prologue_fp8_w8a16.hpp`)

## 1. Environment & Methodology

| Component | Configuration |
| --- | --- |
| Hardware | Ascend Atlas A3 (`Ascend910_9382`, 24 AIC + 48 AIV cores per die, 1.745 GHz, 192 MB L2 cache, 62.7 GB HBM per die) |
| Software | CANN 9.2.1, PyTorch 2.10.0, `torch_npu 2.10.0.post7`, `transformers 5.14.1` |
| Build | `BUILD_CATLASS_MODULE=ON ./build.sh -a kernels Ascend910_9382` |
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
   - `Alignment = 128` padded `128`-element rows up to `256`, wasting 50% of UB capacity and vector cycles on `N_tile = 128`.
   - Mixing Level-2 (`count`) and Level-0 (`mask, repeat`) AscendC vector APIs triggered repeated `MOV CTRL` mode-switching stalls.
   - `DataCopyPad` was used unconditionally even for 32-byte-aligned 2D loads/stores, and `loadAllTileScales` used a full `PipeBarrier<PIPE_ALL>()` instead of a targeted `MTE2 -> S` event.
   - The `MTE2 -> V -> MTE3` chunk loop lacked lookahead prefetching of chunk `ldx + 1`.
3. **Decode wave quantization waste (`M <= 32`):** With `L1TileN = 256`, shapes such as `N = 4096` (16 tiles) or `N = 3584` (14 tiles) leave 8–10 of the 24 AIC cores idle (and `N = 7168` produces 28 tiles = 2 waves with only 4 tiles in wave 2).
4. **Large-K prefill activation re-read (`down_proj`, `K = 18944`):** With `N_tile = 128`, `N = 3584` has 28 N-tiles, causing the `77.6 MB` activation matrix `A` to be read 28 times (`2.17 GB` total HBM traffic) while a full double-buffered `K x 256` strip (`232 MB`) exceeds the 192 MB L2 cache.
5. **Skewed MoE stragglers & empty experts (`gmm_wfp8a16.hpp`):** Iterating experts in linear index order caused heavy experts near the end of the expert list to form tail stragglers; zero-token experts were not skipped cleanly; `groupList` was re-read from GM repeatedly; `uint32_t` `k * n` offset arithmetic could overflow on large expert tables.
6. **Host launch & oversized workspace overhead (`catlass_matmul_fp8.cpp`, `catlass_gmm_fp8.cpp`):** Per-call `aclGetDeviceCapability`, `PlatformAscendCManager::GetCoreNumAic()`, and `std::map` string dtype lookup added host latency, and `catlass_gmm_fp8.cpp` allocated `M * N * sizeof(bf16)` workspace even when the kernel only needed a few megabytes of ping-pong buffers.

## 3. Kernel & Host Optimizations

### 3.1 Software-Pipelined Pure Level-0 FP8-to-BF16 Dequantizer
In `csrc/catlass/utils/gemm/tile/cast_fp8_to_bf16_with_scale.hpp`:
- **Workspace-free 5-op bitwise E4M3FN → FP16 decode:** `Cast<half, uint8_t>` → `Adds(1024)` → `ShiftLeft(8)` → `ShiftRight<int16_t>(1)` → `And(0xBFFF)` (exact for all normals and subnormals, zero LUT bank conflicts).
- **Pure Level-0 NORMAL mode:** Every vector instruction uses explicit Level-0 `(mask=128` for 16-bit, `mask=64` for 32-bit, `repeat)` calls, eliminating `MOV CTRL` mode-switching stalls.
- **Exact FP32 block scaling:** Preserves full 23-bit FP32 `Muls<float>` precision (`bad = 0` against FP32 golden) with a single contiguous `Muls<float>` call when `N_tile = 128` and 4 strided calls when `N_tile = 256` (zero per-row scalar loop overhead). Note that FP16 scale approximation was evaluated and rejected because 10-bit scale truncation introduced coherent block bias failing `atol=1e-2, rtol=1e-2`.
- **`Alignment = 64` + 2D aligned `DataCopy` fast path:** Eliminates 50% padding waste on `N_tile = 128` and switches to hardware 2D `DataCopy` whenever `tileLen % 32 == 0 && srcStride % 32 == 0`, with `DataCopyPad` fallback for unaligned tails.
- **Lookahead MTE2/V/MTE3 software pipelining:** Issues `IssueLoad(ldx + 1)` before waiting on `ldx` and releases `SetFlag<V_MTE2>` immediately after `Cast<half, uint8_t>` consumes `srcTensor`.
- **Guarded AIV-only ctor/dtor** (`if constexpr (g_coreType == AscendC::AIV)`) and targeted `SetFlag/WaitFlag<MTE2_S>(EVENT_ID3)` in `block_mmad_pingpong_with_prologue_fp8_w8a16.hpp` replacing `PipeBarrier<PIPE_ALL>()`.

### 3.2 L2-Resident B-Strip Reuse (`FP8W8A16MatmulStripReuse`)
In `csrc/catlass/utils/gemm/kernel/mm_wfp8a16.hpp` and `block_mmad_pingpong_with_prologue_fp8_w8a16.hpp`:
- Dequantizes each `K x N_tile` column strip **once** into a per-core L2-resident BF16 strip buffer and reuses it across `mGroup = 1..4` consecutive M-tiles (selected via wave-cost-aware `SelectMGroup`).
- Keeps total strip workspace strictly **`<= 96 MB`** (50% of the 192 MB L2 cache) via `STRIP_STAGES = 2` (double-buffered, overlapping AIV dequantization of strip `iter + 1` with AIC Cube execution of strip `iter`) or `STRIP_STAGES = 1` when `4096 < K <= 8192` with `N_tile = 256`. Exceeding 96 MB causes L2 capacity eviction into HBM and halves effective strip bandwidth.
- Uses `syncPerKTile = true` only on the first strip (`iter == 0, mSub == 0`, or `mSub == 0` for `STRIP_STAGES = 1`) with `kLoopIdx & 1u` flag indexing (preventing parity drift on odd `kTileCount`) for low startup latency, and `syncPerKTile = false` on all reused M-tiles and prefetched strips so the AIC runs pure native BF16 Cube GEMM with zero per-K-tile cross-core syncs.
- Sets `CACHE_MODE_DISABLE` on single-use FP8 `gmPrologueB` reads so raw FP8 weights do not evict dequantized BF16 strips from L2.

### 3.3 Small-M Split-K (`FP8W8A16MatmulSplitK`) & Large-K Prefill (`FP8W8A16MatmulStripReuseSplitK`)
- **Small-M Split-K (`M <= 16`, or `M <= 32 && K >= 8192`):** Splits `K` along 128-row scale boundaries (`SelectFP8SplitK`) across all 24 AIC + 48 AIV cores to eliminate wave quantization waste. Each slice accumulates independently in FP32 (`CACHE_MODE_DISABLE`), synchronizes via `AscendC::SyncAll<false>()`, and performs cooperative 48-AIV FP32 → BF16 reduction.
- **Large-K Prefill (`M > 256 && 8192 < K <= 32768`, e.g., `down_proj` `K = 18944`):** Uses `FP8W8A16MatmulStripReuseSplitK` with `128x256x256` tiles, `STRIP_STAGES = 1`, and `splitK = ceil(K / 6400)`. This cuts activation `A` HBM re-reads in half (`28 -> 14` N-tiles), keeps the B-strip at `<= 79 MB` inside L2, prevents FP32 partial writes from evicting L2 via `CACHE_MODE_DISABLE`, and uses 64 KB (`kChunkMax = 16384`) cooperative AIV reduction chunks.

### 3.4 Grouped Matmul LPT Scheduling & Expert Strip Reuse (`GroupedMatmulSliceMFP8W8A16StripReuse`)
In `csrc/catlass/utils/gemm/kernel/gmm_wfp8a16.hpp`:
- **Preloaded `groupList` (up to 512 experts) + zero-M expert skipping:** Reads `groupList` once into registers, skips empty experts completely, and uses `int64_t` byte/element offsets throughout to prevent `uint32_t` overflow.
- **Longest-Processing-Time (LPT) descending-M insertion sort:** Sorts active experts by descending token count `actualM` so heavy experts launch first across all cores and small experts backfill the tail, eliminating straggler stalls on skewed MoE routing.
- **Adaptive B-strip reuse for heavy experts:** Groups up to 4 M-tiles per expert onto a single L2-resident B-strip (`STRIP_STAGES = 2` for `K <= 4096`; `STRIP_STAGES = 1` for `4096 < K <= 8192`), while lightweight decode experts use low-overhead `STAGES = 2` ping-pong tiles.
- **Right-sized host workspace & cached core count:** Eliminates dead `aclGetDeviceCapability`, caches `aicCoreNum`, fast-paths `"bf16"`/`"bfloat16"`, and allocates exact L2-friendly workspace matching the dispatched kernel.

## 4. Before / After Profiling Results (`msprof`)

| Regime | Metric | Baseline | Optimized | Improvement |
| --- | --- | ---: | ---: | ---: |
| **MM Prefill** `(1024, 7168, 7168)` | Task Duration | `865.3 us` | **`405.7 us`** | **2.13x faster** |
| | `aic_mac_ratio` | `0.379` | **`0.809`** | **+2.13x** |
| | `aiv_vec_ratio` | `0.921` | **`0.385`** | **-53.6 pt** |
| | `aic_mte2_ratio` | `0.446` | **`0.898`** | **+45.2 pt** |
| **MM Decode** `(16, 14336, 4096)` | Task Duration | `176.3 us` | **`136.3 us`** | **1.29x faster** |
| | `aiv_vec_ratio` | `0.873` | **`0.791`** | **-8.2 pt** |
| **GMM Decode** `G=32, M=256, 4096, 7168` | Task Duration | `1894.8 us` | **`1593.1 us`** | **1.19x faster** |
| **GMM Skewed** `G=32, M=4120, 4096, 7168` | Task Duration | `2856.6 us` | **`2122.6 us`** | **1.35x faster** |
| | `aic_mac_ratio` | `0.206` | **`0.382`** | **+1.85x** |
| | `aiv_vec_ratio` | `0.920` | **`0.715`** | **-20.5 pt** |

## 5. Single-Operator Benchmark Results

All results below were measured on a clean build (`BUILD_CATLASS_MODULE=ON ./build.sh -a kernels Ascend910_9382`) on `Ascend910_9382`. Every tested case passed `atol=1e-2, rtol=1e-2` with zero mismatches (`29/29` in `test_mm_wfp8a16.py` and `16/16` in `test_gmm_wfp8a16.py`).

### 5.1 `softfp8_w8a16_matmul` vs `torch.matmul` (BF16)

> **Note on L2-warm vs L2-cold timing:** In isolated single-op microbenchmarks without an L2 flush, BF16 weights smaller than 192 MB stay resident in L2 (`~2 TB/s`), artificially favoring BF16 on small-M decode. With `--l2-cold` (256 MB flush between iterations, matching multi-layer LLM weight streaming from HBM), Soft-FP8 decode reaches **91.5%–140.8% of BF16**. Both modes are reported below.

| Case | `(M, N, K)` | Baseline FP8 (warm) | Final FP8 (warm) | Warm Speedup | Warm `% BF16` | L2-Cold BF16 | L2-Cold FP8 | L2-Cold `% BF16` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `decode_m1_7168` | `(1, 7168, 7168)` | `210.3 us` | `118.6 us` | **1.77x** | `46.8%` | `229.0 us` | **`162.6 us`** | **140.8%** |
| `decode_m4_7168` | `(4, 7168, 7168)` | `206.5 us` | `135.5 us` | **1.52x** | `40.8%` | `217.6 us` | **`174.6 us`** | **124.6%** |
| `decode_m8_14336_4096` | `(8, 14336, 4096)` | `191.1 us` | `154.6 us` | **1.24x** | `35.3%` | `257.3 us` | **`200.9 us`** | **128.1%** |
| `decode_m16_2112_7168` | `(16, 2112, 7168)` | `127.6 us` | `83.3 us` | **1.53x** | `76.4%` | `90.7 us` | **`99.2 us`** | **91.5%** |
| `decode_m16_14336_4096` | `(16, 14336, 4096)` | `183.6 us` | `153.4 us` | **1.20x** | `35.3%` | `248.2 us` | **`209.3 us`** | **118.6%** |
| `decode_m32_28672_7168` | `(32, 28672, 7168)` | `473.1 us` | **`371.0 us`** | **1.28x** | **96.0%** | `573.0 us` | **`561.5 us`** | **102.0%** |
| `decode_m64_4096_4096` | `(64, 4096, 4096)` | `98.2 us` | `72.1 us` | **1.36x** | `45.3%` | `80.9 us` | **`83.5 us`** | **96.8%** |
| `prefill_m512_7168` | `(512, 7168, 7168)` | `472.3 us` | `248.9 us` | **1.90x** | `72.3%` | `336.5 us` | `435.3 us` | `77.3%` |
| `prefill_m1024_7168_7168` | `(1024, 7168, 7168)` | `902.9 us` | `429.3 us` | **2.10x** | `79.4%` | `511.9 us` | **`560.6 us`** | **91.3%** |
| `prefill_m2048_18944_3584` | `(2048, 18944, 3584)` | `2148.1 us` | **`958.7 us`** | **2.24x** | **95.7%** | `1061.5 us` | **`1077.6 us`** | **98.5%** |
| `prefill_m2048_3584_18944` | `(2048, 3584, 18944)` | — | `1349.6 us` | — | `70.9%` | `1175.0 us` | `1410.0 us` | `83.3%` |
| `prefill_m4096_6144_2112` | `(4096, 6144, 2112)` | `1008.5 us` | `435.8 us` | **2.31x** | `89.0%` | `457.9 us` | **`501.2 us`** | **91.3%** |
| `prefill_m4096_4096_4096` | `(4096, 4096, 4096)` | `1174.3 us` | `535.3 us` | **2.19x** | `81.8%` | `539.6 us` | `631.4 us` | `85.5%` |

### 5.2 `softfp8_w8a16_grouped_matmul` vs `torch_npu.npu_grouped_matmul` (BF16)

| Case | `(G, M, N, K)` | Baseline FP8 (warm) | Final FP8 (warm) | Warm Speedup | Warm `% BF16` | L2-Cold BF16 | L2-Cold FP8 | L2-Cold `% BF16` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gmm_dec_g16_m8_4096` | `(16, 128, 4096, 4096)` | `595.2 us` | `472.6 us` | **1.26x** | `76.8%` | `444.2 us` | `590.7 us` | `75.2%` |
| `gmm_dec_g32_m8_4096_7168` | `(32, 256, 4096, 7168)` | `1921.3 us` | `1602.9 us` | **1.20x** | `77.4%` | `1388.8 us` | `1708.3 us` | `81.3%` |
| `gmm_dec_qwen3_g128_m4_1536_2048` | `(128, 512, 1536, 2048)` | `934.4 us` | `752.9 us` | **1.24x** | `80.5%` | `672.0 us` | `827.6 us` | `81.2%` |
| `gmm_pre_g8_m256_4096` | `(8, 2048, 4096, 4096)` | `601.1 us` | **`342.8 us`** | **1.75x** | **106.0%** | `546.0 us` | **`493.7 us`** | **110.6%** |
| `gmm_pre_g16_m256_4096_2048` | `(16, 4096, 4096, 2048)` | `649.1 us` | **`311.7 us`** | **2.08x** | **118.2%** | `532.9 us` | **`476.5 us`** | **111.8%** |
| `gmm_pre_g32_m128_4096_7168` | `(32, 4096, 4096, 7168)` | `1927.4 us` | `1637.1 us` | **1.18x** | `79.2%` | `1635.0 us` | **`1761.0 us`** | **92.8%** |
| `gmm_pre_qwen3_g128_m64_1536_2048` | `(128, 8192, 1536, 2048)` | `929.5 us` | `753.4 us` | **1.23x** | `79.1%` | `764.2 us` | **`852.8 us`** | **89.6%** |
| `gmm_skew_g16_m2048_4096` | `(16, 2048, 4096, 4096)` | `946.5 us` | `574.4 us` | **1.65x** | `83.3%` | `670.1 us` | **`700.4 us`** | **95.7%** |
| `gmm_skew_g32_m4096_4096_7168` | `(32, 4120, 4096, 7168)` | `3124.2 us` | `2116.5 us` | **1.48x** | `83.1%` | `1887.9 us` | `2219.7 us` | `85.0%` |
| `gmm_skew0_g32_m2048_4096` | `(32, 2048, 4096, 4096)` | `1151.9 us` | `407.8 us` | **2.82x** | `75.9%` | `490.7 us` | `605.7 us` | `81.0%` |
| `gmm_skew0_qwen3_g128_m2048` | `(128, 2048, 1536, 2048)` | `729.9 us` | `451.9 us` | **1.62x** | `77.8%` | `449.3 us` | `548.2 us` | `82.0%` |

## 6. End-to-End (E2E) Model Benchmark & Accuracy

Both models were benchmarked at identical parallel configuration (`TP = 1` on a single `Ascend910_9382` die) using `benchmark/softfp8/bench_softfp8_e2e.py`.

### 6.1 `Qwen3-30B-A3B` MoE (24 layers, 128 experts, top-8, TP=1)

Exercises both `softfp8_w8a16_grouped_matmul` (all MoE experts, vs `torch_npu.npu_grouped_matmul`) and `softfp8_w8a16_matmul` (all attention linear layers). Memory dropped from **~29.6 GB to 15.14 GB (1.95x)**.

| Regime | BF16 Throughput | Soft-FP8 Throughput | `% of BF16` |
| --- | ---: | ---: | ---: |
| Prefill `(B=1, S=512)` | `7,428.3 tok/s` | **`6,827.3 tok/s`** | **91.9%** |
| Prefill `(B=1, S=1024)` | `11,161.6 tok/s` | **`10,253.3 tok/s`** | **91.9%** |
| Prefill `(B=1, S=2048)` | `14,690.4 tok/s` | **`13,731.4 tok/s`** | **93.5%** |
| Decode `(B=1)` | `18.7 tok/s` | **`19.2 tok/s`** | **102.7%** |
| Decode `(B=8)` | `146.2 tok/s` | **`152.1 tok/s`** | **104.0%** |
| Decode `(B=16)` | `301.2 tok/s` | **`305.5 tok/s`** | **101.4%** |
| Decode `(B=32)` | `587.7 tok/s` | **`600.8 tok/s`** | **102.2%** |

- **Accuracy:** Prompt next-token logit cosine similarity `0.9975`, prompt top-1 match `3/3`, passage logit cosine `0.9935` (`91.7%` top-1 agreement).

### 6.2 `Qwen2.5-7B` Dense (Full 28 layers, fused QKV + gate/up projections, TP=1)

Fuses `q/k/v` and `gate/up` identically for both BF16 and Soft-FP8 (matching production SGLang linear layouts). Memory dropped from **14.24 GB to 8.13 GB (1.75x)**.

| Regime | BF16 Throughput | Soft-FP8 Throughput | `% of BF16` |
| --- | ---: | ---: | ---: |
| Prefill `(B=1, S=512)` | `9,795.4 tok/s` | **`8,901.3 tok/s`** | **90.9%** |
| Prefill `(B=1, S=1024)` | `13,126.6 tok/s` | `11,395.2 tok/s` | `86.8%` |
| Prefill `(B=1, S=2048)` | `14,116.8 tok/s` | **`13,060.3 tok/s`** | **92.5%** |
| Decode `(B=1)` | `37.2 tok/s` | `30.5 tok/s` | `82.0%` |
| Decode `(B=8)` | `293.3 tok/s` | `239.8 tok/s` | `81.8%` |
| Decode `(B=16)` | `588.0 tok/s` | `482.1 tok/s` | `82.0%` |
| Decode `(B=32)` | `1,175.3 tok/s` | `965.7 tok/s` | `82.2%` |

- **Accuracy:** Passage perplexity **BF16 `23.2577` vs Soft-FP8 `23.1890`**, passage logit cosine similarity **`0.9992`** (`96.3%` top-1 agreement), prompt logit cosine **`0.9985`**, prompt top-1 match **`3/3`**.

## 7. Reproduction Commands

```bash
# 1. Build & install with CATLASS module enabled
BUILD_CATLASS_MODULE=ON ./build.sh -a kernels Ascend910_9382
pip install --force-reinstall --no-deps output/*.whl

# 2. Run single-operator unit & regression accuracy tests (29 MM + 16 GMM cases)
python3 tests/python/sgl_kernel_npu/test_mm_wfp8a16.py
python3 tests/python/sgl_kernel_npu/test_gmm_wfp8a16.py

# 3. Run reproducible single-operator benchmarks (warm & L2-cold)
python3 benchmark/softfp8/bench_softfp8_ops.py --out-json results_warm.json
python3 benchmark/softfp8/bench_softfp8_ops.py --l2-cold --skip-acc --out-json results_cold.json

# 4. Run reproducible E2E benchmarks (MoE & Dense)
python3 benchmark/softfp8/bench_softfp8_e2e.py \
  --model /path/to/Qwen3-30B-A3B --model-type moe --num-layers 24 --out-json e2e_qwen3_moe.json
python3 benchmark/softfp8/bench_softfp8_e2e.py \
  --model /path/to/Qwen2.5-7B --model-type dense --fuse-projections --out-json e2e_qwen25_7b.json
```
