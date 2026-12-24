// SPDX-License-Identifier: Apache-2.0
// Host-only 64-bit LoRA weight address arithmetic and launch-bound checks for
// sgemmv_expand.
#include <cstdint>
#include <iostream>
#include <limits>

#include "sgemmv_expand_tiling.h"

namespace {

bool CheckEqual(const char *label, uint64_t actual, uint64_t expected) {
  if (actual != expected) {
    std::cerr << label << " mismatch: actual=" << actual
              << " expected=" << expected << "\n";
    return false;
  }
  return true;
}

bool CheckLaunch(const char *label, uint64_t batch, uint64_t slices,
                 uint64_t aiv, bool expectOk, uint32_t expectedTokensPerCore,
                 uint32_t expectedBlockDim) {
  uint32_t tokensPerCore = 0;
  uint32_t blockDim = 0;
  const bool ok = optiling::ComputeSgemmvExpandLaunch(batch, slices, aiv,
                                                      tokensPerCore, blockDim);
  if (ok != expectOk) {
    std::cerr << label << " status mismatch: actual=" << ok
              << " expected=" << expectOk << "\n";
    return false;
  }
  if (!expectOk) {
    return true;
  }
  return CheckEqual(label, tokensPerCore, expectedTokensPerCore) &&
         CheckEqual(label, blockDim, expectedBlockDim);
}

} // namespace

int main() {
  constexpr uint64_t kMaxU32 = std::numeric_limits<uint32_t>::max();

  // Case 1: Realistic multi-adapter 3-slice QKV LoRA table within the
  // documented contract (16-element aligned slice offsets [0, 4096, 8192,
  // 12288], rank=64): singleLoRAWeightLen fits in uint32_t, while reqLoRAIndex
  // * singleLoRAWeightLen > UINT32_MAX.
  constexpr uint32_t kOutDim = 12288;
  constexpr uint32_t kRank = 64;
  constexpr uint32_t kSliceOffset = 8192;
  constexpr uint32_t kAdapterIdx = 6000;
  constexpr uint64_t kSingleLen =
      optiling::ComputeSingleLoRAWeightLen(kRank, kOutDim);
  static_assert(kSingleLen == 786432ULL, "singleLoRAWeightLen mismatch");

  constexpr uint64_t kReqOffset = optiling::ComputeReqLoRAWeightOffset(
      kAdapterIdx, kSingleLen, kSliceOffset, kRank);
  constexpr uint64_t kExpectedReqOffset = 6000ULL * 786432ULL + 8192ULL * 64ULL;
  static_assert(kReqOffset == kExpectedReqOffset,
                "reqLoRAWeightOffset overflowed 32-bit");
  static_assert(kReqOffset > kMaxU32, "Case 1 must exceed UINT32_MAX");

  constexpr uint64_t kTileOffset =
      optiling::ComputeWeightTileOffset(kReqOffset, 7, kRank, kRank);
  constexpr uint64_t kExpectedTileOffset =
      kExpectedReqOffset + 7ULL * (8192ULL / 64ULL) * 64ULL;
  static_assert(kTileOffset == kExpectedTileOffset,
                "Case 1 tile offset mismatch");

  // Case 2: Contract-valid reachable coordinates where singleLen, sliceTerm,
  // reqOffset, and tileTerm each exceed UINT32_MAX (16-aligned int32
  // slice_offsets [0, 1073741808, 2147483632], maxRank=64, adapter=1, slice=1,
  // progress=1000000).
  constexpr uint32_t kReachSliceOffset = 1073741808U;
  constexpr uint32_t kReachOutDim = 2147483632U;
  constexpr uint32_t kReachRank = 64U;
  constexpr uint32_t kReachProgress = 1000000U;
  constexpr uint64_t kReachSingleLen =
      optiling::ComputeSingleLoRAWeightLen(kReachRank, kReachOutDim);
  static_assert(kReachSingleLen == 137438952448ULL && kReachSingleLen > kMaxU32,
                "reachable singleLoRAWeightLen wrapped 32-bit");

  constexpr uint64_t kReachSliceTerm =
      static_cast<uint64_t>(kReachSliceOffset) * kReachRank;
  static_assert(kReachSliceTerm == 68719475712ULL && kReachSliceTerm > kMaxU32,
                "slice term must exceed UINT32_MAX");

  constexpr uint64_t kReachReqOffset = optiling::ComputeReqLoRAWeightOffset(
      1, kReachSingleLen, kReachSliceOffset, kReachRank);
  static_assert(kReachReqOffset == 206158428160ULL,
                "reachable reqLoRAWeightOffset wrapped 32-bit");

  constexpr uint64_t kReachTileTerm =
      static_cast<uint64_t>(kReachProgress) *
      (optiling::SGEMMV_EXPAND_W_IN_TILE_NUM_ELEMENTS / kReachRank) *
      kReachRank;
  static_assert(kReachTileTerm == 8192000000ULL && kReachTileTerm > kMaxU32,
                "tile term must exceed UINT32_MAX");

  constexpr uint64_t kReachTileOffset = optiling::ComputeWeightTileOffset(
      kReachReqOffset, kReachProgress, kReachRank, kReachRank);
  static_assert(kReachTileOffset == 214350428160ULL,
                "reachable tile offset wrapped 32-bit");

  // Runtime checks through volatile inputs so sanitizers exercise actual
  // codegen.
  volatile uint32_t vOutDim = kOutDim;
  volatile uint32_t vRank = kRank;
  volatile uint32_t vSliceOffset = kSliceOffset;
  volatile uint32_t vAdapter = kAdapterIdx;
  volatile uint32_t vReachOutDim = kReachOutDim;
  volatile uint32_t vReachRank = kReachRank;
  volatile uint32_t vReachSliceOffset = kReachSliceOffset;
  volatile uint32_t vReachProgress = kReachProgress;

  const uint64_t rtSingleLen =
      optiling::ComputeSingleLoRAWeightLen(vRank, vOutDim);
  const uint64_t rtReqOffset = optiling::ComputeReqLoRAWeightOffset(
      vAdapter, rtSingleLen, vSliceOffset, vRank);
  const uint64_t rtTileOffset =
      optiling::ComputeWeightTileOffset(rtReqOffset, 7, vRank, vRank);
  const uint64_t rtReachSingleLen =
      optiling::ComputeSingleLoRAWeightLen(vReachRank, vReachOutDim);
  const uint64_t rtReachReqOffset = optiling::ComputeReqLoRAWeightOffset(
      1, rtReachSingleLen, vReachSliceOffset, vReachRank);
  const uint64_t rtReachTileOffset = optiling::ComputeWeightTileOffset(
      rtReachReqOffset, vReachProgress, vReachRank, vReachRank);

  bool ok = true;
  ok &= CheckEqual("rtSingleLen", rtSingleLen, kSingleLen);
  ok &= CheckEqual("rtReqOffset", rtReqOffset, kExpectedReqOffset);
  ok &= CheckEqual("rtTileOffset", rtTileOffset, kExpectedTileOffset);
  ok &= CheckEqual("rtReachSingleLen", rtReachSingleLen, kReachSingleLen);
  ok &= CheckEqual("rtReachReqOffset", rtReachReqOffset, kReachReqOffset);
  ok &= CheckEqual("rtReachTileOffset", rtReachTileOffset, kReachTileOffset);
  if (rtReqOffset <= kMaxU32 ||
      rtReqOffset == static_cast<uint32_t>(rtReqOffset)) {
    return 1;
  }

  // Launch-bound checks: ragged multi-slice coverage and 65535 blockDim cap.
  ok &= CheckLaunch("batch41_s2_aiv40", 41, 2, 40, true, 2, 42);
  ok &= CheckLaunch("batch49_s2_aiv48", 49, 2, 48, true, 2, 50);
  ok &= CheckLaunch("batch97_s3_aiv40", 97, 3, 40, true, 3, 99);
  ok &= CheckLaunch("batch97_s3_aiv48", 97, 3, 48, true, 3, 99);
  ok &= CheckLaunch("batch63_s2048_aiv40", 63, 2048, 40, true, 3, 43008);
  ok &= CheckLaunch("slices_65535_cap_ok", 63, 65535, 40, true, 63, 65535);
  ok &= CheckLaunch("slices_65536_cap_reject", 63, 65536, 40, false, 0, 0);
  ok &= CheckLaunch("slices_70000_cap_reject", 63, 70000, 40, false, 0, 0);
  ok &= CheckLaunch("zero_batch_reject", 0, 2, 40, false, 0, 0);
  if (!ok) {
    return 1;
  }

  std::cout << "test_sgemmv_expand_offset OK: reqOffset=" << rtReqOffset
            << " reachTileOffset=" << rtReachTileOffset << "\n";
  return 0;
}
