# Soft-FP8 Matmul & Grouped Matmul Optimization Guide

This guide documents the profiling analysis, architectural bottlenecks, kernel and host optimizations, and verified single-operator and end-to-end (E2E) results for:

- `sgl_kernel_npu.operators.matmul.softfp8_w8a16_matmul` (`csrc/matmul/softfp8_w8a16_matmul/`, `python/sgl_kernel_npu/sgl_kernel_npu/operators/matmul/softfp8_w8a16_matmul.py`)
- `sgl_kernel_npu.operators.matmul.softfp8_w8a16_grouped_matmul` (`csrc/matmul/softfp8_w8a16_grouped_matmul/`, `python/sgl_kernel_npu/sgl_kernel_npu/operators/matmul/softfp8_w8a16_grouped_matmul.py`)
- Shared FP8-to-BF16 dequantization prologue and block MMAD (`csrc/matmul/common/softfp8/tile/cast_fp8_to_bf16_with_scale.hpp`, `csrc/matmul/common/softfp8/block/block_mmad_pingpong_with_prologue_fp8_w8a16.hpp`)

## 1. Environment & Methodology

| Component | Configuration |
| --- | --- |
| Hardware | Ascend Atlas A3 (`Ascend910_9382`, 24 AIC + 48 AIV cores per die, 192 MB L2 cache, 65.5 GB HBM per die, 2 dies for TP=2) |
| Software | CANN 9.2.0 (`V100R001C12SPC001B237`), PyTorch 2.10.0, `torch_npu 2.10.0.post7`, `transformers 5.27.1` |
| Build | `python3 setup.py --make-clean --arch-version 2201 --ops softfp8_w8a16_matmul,softfp8_w8a16_grouped_matmul --artifact wheel --without-third-party -j 16` (see Section 7). Sections 5 and 6 report measurements collected directly through the current public ACLNN APIs (`sgl_kernel_npu.operators.matmul`). The historical before/after `msprof` pipe-utilization breakdown in Sections 2 and 4 was captured on the pre-migration `csrc/catlass` layout (`Ascend910_9382`, CANN 9.2.1) for the same underlying kernels. |
| Accuracy Criteria | Single-op: `torch.allclose(..., atol=1e-2, rtol=1e-2)` vs FP32 golden reference (`acc_ok: true` only when checked; skipped checks emit `acc_ok: null` with `acc_skip_reason`); E2E: PPL, next-token logit cosine similarity, top-1 agreement, and greedy token match |
| Single-Op Timing | Median of 50 iterations (warm) and 20 iterations with a 256 MB L2 cache flush (`--l2-cold`) to reflect real multi-layer HBM weight streaming; GMM also reports warm `NPUGraph` replay (10 calls/replay) to isolate eager `groupList.to(at::kCPU)` validation sync overhead |

## 2. Baseline Profiling & Bottleneck Analysis

Profiling the pre-migration baseline kernels with `msprof --aic-metrics=PipeUtilization` across four representative regimes revealed a single dominant root cause: **AIV vector saturation (87–92% utilization)** combined with **repeated redundant weight dequantization** and **wave quantization waste**.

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

### 3.4 Grouped Matmul Scheduling & Expert Strip Reuse (`GroupedMatmulSliceMFP8W8A16StripReuse`)
In `csrc/matmul/softfp8_w8a16_grouped_matmul/op_kernel/gmm_wfp8a16.hpp`:
- **Preloaded `groupList` (up to 512 experts) + zero-M expert skipping:** Reads `groupList` once into registers, skips empty experts completely across all paths, and uses `int64_t` byte/element offsets throughout to prevent `uint32_t` overflow.
- **Per-path expert scheduling:** The cached B-strip reuse path (`G <= 512`) sorts active experts by descending token count `actualM` (LPT insertion sort) so heavy experts launch first across all cores; the standard cached ping-pong path (`G <= 512`) schedules two buckets (`M > 128` before `0 < M <= 128`); the `G > 512` fallback walks experts in group-index order.
- **Adaptive B-strip reuse & tile-width dispatch:**
  - `K <= 4096, G <= 16 && M <= G * 16`: 2-stage `128x128x256` 16K `StripReuse` (higher core parallelism for small-G decode).
  - `K <= 4096` (other, e.g., `Qwen3 G = 128` or prefill): 2-stage `128x256x256` 16K `StripReuse` (wider 256B HBM bursts and half the strip count).
  - `4096 < K <= 8192, M <= G * 64` (decode / moderate MoE): 2-stage `128x128x256` 16K `StripReuse` (`<= 96 MB` in L2, eliminates all per-K-tile syncs and stride-32 `Muls` bank conflicts, boosting `gmm_dec_g32` from `1593 us` to `1313.5 us`).
  - `4096 < K <= 8192, M > G * 64` (heavy prefill experts): 1-stage `128x256x256` 16K `StripReuse` (`<= 96 MB`, halves activation `A` re-reads).
  - `K > 8192`: `128x256x256` 8K standard K-tile ping-pong.
- **Right-sized host tiling, base-format support & eager `groupList` validation (`op_host/softfp8_w8a16_grouped_matmul.cpp` & `torch_adapter.cpp`):** Computes exact L2-friendly workspace sizes in CANN tiling, accepts contiguous base (non-fractal) NPU storage formats (including `ACL_FORMAT_NCHW` from reshaped 4D attention activations), and validates non-decreasing `groupList` prefix sums ending at `M` in eager mode (`groupList.to(at::kCPU)` — skipped during `NPUGraph` capture/replay).

## 4. Historical Before / After Profiling Results (`msprof`)

Collected on the pre-migration `csrc/catlass` layout (`Ascend910_9382`, CANN 9.2.1) to verify the kernel-level pipe utilization improvements:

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

## 5. Single-Operator Benchmark Results (Current Public ACLNN APIs)

All measurements below were collected directly through `sgl_kernel_npu.operators.matmul.softfp8_w8a16_matmul` and `sgl_kernel_npu.operators.matmul.softfp8_w8a16_grouped_matmul` on `Ascend910_9382` (CANN 9.2.0, PyTorch 2.10.0, `torch_npu 2.10.0.post7`) using `benchmark/softfp8/bench_softfp8_ops.py`.

**Correctness verification:** The public-interface pytest suites (`tests/python/operators/matmul/test_softfp8_w8a16_matmul.py` and `tests/python/operators/matmul/test_softfp8_w8a16_grouped_matmul.py`) define **50 test items** in total (`18` selected by default because `pytest.ini` sets `addopts = -m "not extra_checks"`, `32` additional `extra_checks` covering edge shapes, invalid inputs including interior-decreasing `group_list`, `G = 513` fallback, and 4D-reshaped `NCHW` base-format activations). Both default (`18 passed, 32 deselected`) and full-suite (`pytest -m ""`, **`50 passed in 20.11s`**) runs pass with `atol=1e-2, rtol=1e-2` vs `torch_native`. In `bench_softfp8_ops.py`, every checked shape passes (`acc_ok: true`); large shapes above the CPU golden memory limit report `acc_ok: null` with `acc_skip_reason: "size_limit"` (and `--skip-acc` reports `acc_ok: null`, `acc_skip_reason: "skip_acc_flag"`).

**Target (`>= 90%` of BF16) accounting:**
- **L2-cold single-op cases meeting `>= 90%` of BF16 under the current public ACLNN APIs:** HBM-streaming MM decode for `M = 1..32` (`110.3%–118.6%`, 5/5 shapes), MM prefill `prefill_m2048_18944_3584` (`90.6%`), and GMM prefill/skewed shapes `gmm_pre_g8_m256_4096` (`98.7%`), `gmm_pre_g16_m256_4096_2048` (`102.6%`), and `gmm_skew_g16_m2048_4096` (`91.8%`).
- **Remaining gaps & eager adapter cost:** Small-weight L2-warm microbenchmarks (`BF16` resident in 192 MB L2 at ~2 TB/s) and compute/AIV-bound MM prefill shapes (`77.6%–85.4%` L2-cold) remain below 90%. For eager `softfp8_w8a16_grouped_matmul`, the Torch adapter performs a synchronous `groupList.to(at::kCPU)` D2H check on every eager call to reject invalid prefix sums, adding **`+67 to +258 us` (`~130–160 us` typical)** per isolated eager call compared to zero-sync `NPUGraph` replay (see Section 5.2).

### 5.1 `softfp8_w8a16_matmul` vs `torch.matmul` (BF16)

> **Note on L2-warm vs L2-cold timing:** Without an L2 flush, BF16 weights smaller than 192 MB remain L2-resident, heavily favoring BF16 on small-M decode. With `--l2-cold` (256 MB flush between iterations, matching multi-layer LLM weight streaming from HBM), `softfp8_w8a16_matmul` reaches **110.3%–118.6% of BF16** across decode `M = 1..32` (`50.5%` on the small 16 MB `decode_m64_4096_4096` shape where per-call ACLNN launch overhead dominates; `72.7 us` under `NPUGraph`) and **77.6%–90.6% of BF16** across all six prefill shapes (`prefill_m256_6144` through `prefill_m4096_4096_4096`, including `prefill_m2048_3584_18944` at `77.6%` and `prefill_m4096_4096_4096` at `77.9%`).

| Case | `(M, N, K)` | Warm BF16 | Warm FP8 | Warm `% BF16` | L2-Cold BF16 | L2-Cold FP8 | L2-Cold `% BF16` | Acc |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `decode_m1_7168` | `(1, 7168, 7168)` | `55.6 us` | `176.8 us` | `31.4%` | `221.5 us` | **`189.3 us`** | **117.0%** | PASS |
| `decode_m4_7168` | `(4, 7168, 7168)` | `55.7 us` | `174.1 us` | `32.0%` | `222.5 us` | **`195.3 us`** | **114.0%** | PASS |
| `decode_m8_14336_4096` | `(8, 14336, 4096)` | `54.3 us` | `200.0 us` | `27.2%` | `254.4 us` | **`214.4 us`** | **118.6%** | PASS |
| `decode_m16_14336_4096` | `(16, 14336, 4096)` | `54.4 us` | `194.5 us` | `28.0%` | `232.4 us` | **`210.7 us`** | **110.3%** | PASS |
| `decode_m32_28672_7168` | `(32, 28672, 7168)` | `357.7 us` | `426.5 us` | `83.9%` | `571.8 us` | **`497.4 us`** | **115.0%** | skip (`size_limit`) |
| `decode_m64_4096_4096` | `(64, 4096, 4096)` | `50.7 us` | `102.2 us` | `49.6%` | `68.2 us` | `135.1 us` | `50.5%` | PASS |
| `prefill_m256_6144` | `(256, 6144, 6144)` | `69.1 us` | `153.0 us` | `45.2%` | `187.7 us` | `219.8 us` | `85.4%` | PASS |
| `prefill_m1024_7168_7168` | `(1024, 7168, 7168)` | `338.9 us` | `495.4 us` | `68.4%` | `515.5 us` | `622.9 us` | `82.8%` | PASS |
| `prefill_m2048_18944_3584` | `(2048, 18944, 3584)` | `895.2 us` | `1032.0 us` | `86.7%` | `1044.6 us` | **`1153.6 us`** | **90.6%** | skip (`size_limit`) |
| `prefill_m2048_3584_18944` | `(2048, 3584, 18944)` | `950.0 us` | `1209.2 us` | `78.6%` | `1144.3 us` | `1473.9 us` | `77.6%` | PASS |
| `prefill_m4096_6144_2112` | `(4096, 6144, 2112)` | `385.7 us` | `481.4 us` | `80.1%` | `454.8 us` | `564.6 us` | `80.5%` | PASS |
| `prefill_m4096_4096_4096` | `(4096, 4096, 4096)` | `443.0 us` | `598.7 us` | `74.0%` | `535.0 us` | `686.5 us` | `77.9%` | PASS |

### 5.2 `softfp8_w8a16_grouped_matmul` vs `torch_npu.npu_grouped_matmul` (BF16)

Both **eager** (`bench_softfp8_ops.py`, which includes the synchronous `groupList.to(at::kCPU)` validation check inside `csrc/matmul/softfp8_w8a16_grouped_matmul/torch_adapter.cpp`) and **warm `NPUGraph` replay** (10 captured calls/replay, where stream capture bypasses `groupList.to(at::kCPU)`) are reported below to isolate the eager D2H validation cost:

| Case | `(G, M, N, K)` | Warm Eager BF16 / FP8 (`% BF16`) | L2-Cold Eager BF16 | L2-Cold Eager FP8 | L2-Cold `% BF16` | Warm `NPUGraph` BF16 / FP8 (`% BF16`) | Eager Sync Delta | Acc |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | :---: |
| `gmm_dec_g16_m8_4096` | `(16, 128, 4096, 4096)` | `339.6 / 585.1 us` (`58.0%`) | `430.6 us` | `633.5 us` | `68.0%` | `329.1 / 445.0 us` (`74.0%`) | `+130.6 us` | PASS |
| `gmm_dec_g32_m8_4096_7168` | `(32, 256, 4096, 7168)` | `1243.0 / 1568.7 us` (`79.2%`) | `1383.5 us` | `1636.9 us` | `84.5%` | `1227.5 / 1418.3 us` (`86.5%`) | `+129.3 us` | skip (`size_limit`) |
| `gmm_dec_qwen3_g128_m4_1536_2048` | `(128, 512, 1536, 2048)` | `587.1 / 783.4 us` (`74.9%`) | `672.8 us` | `817.9 us` | `82.3%` | `567.9 / 644.4 us` (`88.1%`) | `+160.5 us` | PASS |
| `gmm_pre_g8_m256_4096` | `(8, 2048, 4096, 4096)` | `355.4 / 446.1 us` (`79.7%`) | `533.8 us` | **`541.0 us`** | **98.7%** | `332.8 / 387.9 us` (`85.8%`) | `+67.2 us` | PASS |
| `gmm_pre_g16_m256_4096_2048` | `(16, 4096, 4096, 2048)` | `364.4 / 448.9 us` (`81.2%`) | `528.1 us` | **`514.6 us`** | **102.6%** | `342.6 / 315.7 us` (**108.5%**) | `+258.4 us` | PASS |
| `gmm_pre_g32_m128_4096_7168` | `(32, 4096, 4096, 7168)` | `1298.2 / 1692.0 us` (`76.7%`) | `1615.8 us` | `1818.5 us` | `88.9%` | `1283.0 / 1605.7 us` (`79.9%`) | `+144.9 us` | skip (`size_limit`) |
| `gmm_pre_qwen3_g128_m64_1536_2048` | `(128, 8192, 1536, 2048)` | `600.9 / 798.6 us` (`75.2%`) | `745.2 us` | `855.7 us` | `87.1%` | `609.9 / 700.6 us` (`87.1%`) | `+152.6 us` | PASS |
| `gmm_skew_g16_m2048_4096` | `(16, 2048, 4096, 4096)` | `477.8 / 640.0 us` (`74.7%`) | `672.2 us` | **`732.2 us`** | **91.8%** | `473.2 / 561.4 us` (`84.3%`) | `+144.2 us` | PASS |
| `gmm_skew_g32_m4096_4096_7168` | `(32, 4120, 4096, 7168)` | `1765.6 / 2099.1 us` (`84.1%`) | `1923.8 us` | `2340.4 us` | `82.2%` | `1733.2 / 2104.0 us` (`82.4%`) | `+165.9 us` | skip (`size_limit`) |
| `gmm_skew_g33_m512_4096_7168` | `(33, 512, 4096, 7168)` | `1268.8 / 1575.6 us` (`80.5%`) | `1423.3 us` | `1690.9 us` | `84.2%` | `1264.4 / 1490.1 us` (`84.9%`) | `+118.3 us` | skip (`size_limit`) |
| `gmm_skew0_g32_m2048_4096` | `(32, 2048, 4096, 4096)` | `291.0 / 465.8 us` (`62.5%`) | `477.0 us` | `565.1 us` | `84.4%` | `265.1 / 399.5 us` (`66.4%`) | `+93.3 us` | skip (`size_limit`) |
| `gmm_skew0_qwen3_g128_m2048` | `(128, 2048, 1536, 2048)` | `345.6 / 513.0 us` (`67.4%`) | `437.3 us` | `580.0 us` | `75.4%` | `355.7 / 397.6 us` (`89.5%`) | `+161.6 us` | PASS |

## 6. End-to-End (E2E) Model Benchmark & Accuracy (Current Public ACLNN APIs)

Both models were re-benchmarked directly through `sgl_kernel_npu.operators.matmul` on `Ascend910_9382` using `benchmark/softfp8/bench_softfp8_e2e.py`. Decode mode (`npu_graph_autoregressive` vs `eager`) is recorded per variant and batch size, and `% of BF16` ratios are computed only when BF16 and Soft-FP8 execute in the same decode mode.

### 6.1 `Qwen3-30B-A3B` MoE (Full 48/48 layers, 128 experts, top-8, `TP = 2`, eager)

Exercises both `softfp8_w8a16_grouped_matmul` (all 128 MoE experts across all 48 layers, vs `torch_npu.npu_grouped_matmul`) and `softfp8_w8a16_matmul` (fused QKV and row-parallel O projections with HCCL `all_reduce`). NPU HBM usage dropped from **29.03 GB/rank to 15.11 GB/rank (-48.0%)**.

> **Impact of eager `groupList.to(at::kCPU)` validation:** In eager mode, all 48 layers invoke `softfp8_w8a16_grouped_matmul` twice per forward step (**96 synchronous D2H `groupList` validation checks per step**), adding `~21.5–38.0 ms` per step (`~220–395 us` per GMM call including stream drain). As a result, eager public-API throughput is **80.7%–91.3% of BF16** on prefill (`S = 2048` reaches **91.3%**) and **80.0%–83.7% of BF16** on decode (compared to `93.1%–102.7%` prior to adding eager `groupList.to(at::kCPU)` validation). When deployed inside graph-captured inference (`NPUGraph`), the D2H validation check is skipped during capture/replay.

| Regime | Decode Mode (BF16 / FP8) | BF16 Throughput | Soft-FP8 Throughput | `% of BF16` |
| --- | --- | ---: | ---: | ---: |
| Prefill `(B=1, S=512)` | — | `3,670.6 tok/s` | `3,019.1 tok/s` | `82.3%` |
| Prefill `(B=1, S=1024)` | — | `6,454.3 tok/s` | `5,208.3 tok/s` | `80.7%` |
| Prefill `(B=1, S=2048)` | — | `8,983.4 tok/s` | **`8,203.5 tok/s`** | **91.3%** |
| Decode `(B=1)` | `eager` / `eager` | `9.2 tok/s` | `7.7 tok/s` | `83.7%` |
| Decode `(B=8)` | `eager` / `eager` | `73.7 tok/s` | `60.3 tok/s` | `81.8%` |
| Decode `(B=16)` | `eager` / `eager` | `145.5 tok/s` | `116.4 tok/s` | `80.0%` |
| Decode `(B=32)` | `eager` / `eager` | `289.5 tok/s` | `236.3 tok/s` | `81.6%` |

- **Accuracy:** Passage perplexity **BF16 `24.0888` vs Soft-FP8 `23.9871`**, passage logit cosine similarity **`0.9977`** (`94.5%` top-1 agreement), prompt next-token logit cosine **`0.9996`**, prompt top-1 match **`3/3`**, greedy generation match **`96/96` (100.0% exact token-for-token match)**.

### 6.2 `Qwen2.5-7B` Dense (Full 28/28 layers, fused QKV + gate/up, `TP = 1`, `NPUGraph` autoregressive decode)

Fuses `q/k/v` and `gate/up` and uses `StaticCache + torch.npu.NPUGraph` autoregressive decode (updating `next_tok` and advancing `cur_pos` between every replay step) identically for both BF16 and Soft-FP8. Memory dropped from **14.24 GB to 8.13 GB (-42.9%)**.

| Regime | Decode Mode (BF16 / FP8) | BF16 Throughput | Soft-FP8 Throughput | `% of BF16` |
| --- | --- | ---: | ---: | ---: |
| Prefill `(B=1, S=512)` | — | `9,843.2 tok/s` | **`9,646.7 tok/s`** | **98.0%** |
| Prefill `(B=1, S=1024)` | — | `13,186.0 tok/s` | `11,148.5 tok/s` | `84.5%` |
| Prefill `(B=1, S=2048)` | — | `14,135.7 tok/s` | **`12,738.4 tok/s`** | **90.1%** |
| Decode `(B=1)` | `npu_graph_autoregressive` / `npu_graph_autoregressive` | `54.5 tok/s` | `45.1 tok/s` | `82.8%` |
| Decode `(B=8)` | `npu_graph_autoregressive` / `npu_graph_autoregressive` | `351.0 tok/s` | `293.3 tok/s` | `83.6%` |
| Decode `(B=16)` | `npu_graph_autoregressive` / `npu_graph_autoregressive` | `658.9 tok/s` | `565.1 tok/s` | `85.8%` |
| Decode `(B=32)` | `npu_graph_autoregressive` / `npu_graph_autoregressive` | `1,255.2 tok/s` | `1,093.5 tok/s` | `87.1%` |

- **Accuracy:** Passage perplexity **BF16 `23.2577` vs Soft-FP8 `23.1516`**, passage logit cosine similarity **`0.9992`** (`98.2%` top-1 agreement), prompt logit cosine **`0.9983`**, prompt top-1 match **`3/3`**, greedy generation match **`54/96` (`56.2%`)**.

## 7. Reproduction Commands

```bash
# 1. Build & install the wheel with softfp8_w8a16_matmul and softfp8_w8a16_grouped_matmul
python3 setup.py --make-clean --arch-version 2201 \
  --ops softfp8_w8a16_matmul,softfp8_w8a16_grouped_matmul \
  --artifact wheel --without-third-party -j 16
python3 -m pip install --force-reinstall --no-deps output/sgl_kernel_npu-*.whl

# 2. Run public-interface tests:
#    - Default selection (18 passed, 32 deselected via pytest.ini addopts = -m "not extra_checks")
python3 -m pytest \
  tests/python/operators/matmul/test_softfp8_w8a16_matmul.py \
  tests/python/operators/matmul/test_softfp8_w8a16_grouped_matmul.py \
  --impl=ascendc --impl-ref=torch_native --enable-perf=false -v -rs

#    - Full suite including extra_checks (50 passed)
python3 -m pytest -m "" \
  tests/python/operators/matmul/test_softfp8_w8a16_matmul.py \
  tests/python/operators/matmul/test_softfp8_w8a16_grouped_matmul.py \
  --impl=ascendc --impl-ref=torch_native --enable-perf=false -v -rs

# 3. Run reproducible single-operator benchmarks (warm & L2-cold)
python3 benchmark/softfp8/bench_softfp8_ops.py --out-json results_warm.json
python3 benchmark/softfp8/bench_softfp8_ops.py --l2-cold --out-json results_cold.json

# 4. Run reproducible E2E benchmarks (Full 48L MoE on TP=2 & Full 28L Dense with NPUGraph)
torchrun --nproc_per_node=2 benchmark/softfp8/bench_softfp8_e2e.py \
  --model /path/to/Qwen3-30B-A3B --model-type moe --fuse-projections --out-json e2e_qwen3_30b_tp2.json
python3 benchmark/softfp8/bench_softfp8_e2e.py \
  --model /path/to/Qwen2.5-7B --model-type dense --fuse-projections --use-npu-graph --out-json e2e_qwen25_7b.json
```
