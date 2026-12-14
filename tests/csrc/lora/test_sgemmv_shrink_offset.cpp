// SPDX-License-Identifier: Apache-2.0
// Host-only 64-bit LoRA weight address arithmetic and launch-bound checks for
// sgemmv_shrink.
#include <cstdint>
#include <iostream>
#include <limits>

#include "sgemmv_shrink_tiling.h"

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
  const bool ok = optiling::ComputeSgemmvShrinkLaunch(batch, slices, aiv,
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

  // Case 1: Realistic multi-adapter LoRA table within the documented contract
  // (hidden % 64 == 0, rank in {8,16,32,64}, colIdx=0 since hidden <
  // TILE_LENGTH): singleLoRAWeightLen fits in uint32_t, but reqLoRAIndex *
  // singleLoRAWeightLen > UINT32_MAX.
  constexpr uint32_t kHidden = 8192;
  constexpr uint32_t kRank = 64;
  constexpr uint32_t kSlices = 3;
  constexpr uint32_t kAdapterIdx = 3000;
  constexpr uint64_t kSingleLen =
      optiling::ComputeSingleLoRAWeightLen(kHidden, kRank, kSlices);
  static_assert(kSingleLen == 1572864ULL, "singleLoRAWeightLen mismatch");

  constexpr uint64_t kReqOffset = optiling::ComputeReqLoRAWeightOffset(
      kAdapterIdx, kSingleLen, 2, kRank, kHidden);
  constexpr uint64_t kExpectedReqOffset =
      3000ULL * 1572864ULL + 2ULL * 64ULL * 8192ULL;
  static_assert(kReqOffset == kExpectedReqOffset,
                "reqLoRAWeightOffset overflowed 32-bit");
  static_assert(kReqOffset > kMaxU32, "Case 1 must exceed UINT32_MAX");

  constexpr uint64_t kTileOffset =
      optiling::ComputeWeightTileOffset(kReqOffset, 63, kHidden, 0);
  constexpr uint64_t kExpectedTileOffset = kExpectedReqOffset + 63ULL * kHidden;
  static_assert(kTileOffset == kExpectedTileOffset,
                "Case 1 tile offset mismatch");

  // Case 2: Contract-valid reachable coordinates where singleLen, sliceTerm,
  // reqOffset, and rowTerm each exceed UINT32_MAX (hidden=100663360 divisible
  // by 64, outputDim=128 < hidden, maxRank=64, slices=2, adapter=1, slice=1,
  // row=63, colIdx=1 with colTerm=11776 < hidden).
  constexpr uint32_t kReachHidden = 100663360;
  constexpr uint32_t kReachRank = 64;
  constexpr uint32_t kReachSlices = 2;
  constexpr uint64_t kReachSingleLen = optiling::ComputeSingleLoRAWeightLen(
      kReachHidden, kReachRank, kReachSlices);
  static_assert(kReachSingleLen == 12884910080ULL,
                "reachable singleLoRAWeightLen wrapped 32-bit");
  static_assert(kReachSingleLen > kMaxU32,
                "reachable singleLoRAWeightLen must exceed UINT32_MAX");

  constexpr uint64_t kReachSliceTerm = 1ULL * kReachRank * kReachHidden;
  static_assert(kReachSliceTerm == 6442455040ULL && kReachSliceTerm > kMaxU32,
                "slice term must exceed UINT32_MAX");
  constexpr uint64_t kReachReqOffset = optiling::ComputeReqLoRAWeightOffset(
      1, kReachSingleLen, 1, kReachRank, kReachHidden);
  static_assert(kReachReqOffset == 19327365120ULL,
                "reachable reqLoRAWeightOffset wrapped 32-bit");

  constexpr uint64_t kReachRowTerm = 63ULL * kReachHidden;
  static_assert(kReachRowTerm == 6341791680ULL && kReachRowTerm > kMaxU32,
                "row term must exceed UINT32_MAX");
  constexpr uint64_t kReachTileOffset =
      optiling::ComputeWeightTileOffset(kReachReqOffset, 63, kReachHidden, 1);
  static_assert(kReachTileOffset == 25669168576ULL,
                "reachable tile offset wrapped 32-bit");

  // Case 3 (synthetic helper-level check): exercises colIdx * tileLength >
  // UINT32_MAX (for valid kernel invocations colIdx * TILE_LENGTH < hidden <=
  // UINT32_MAX).
  constexpr uint64_t kSyntheticColTile =
      optiling::ComputeWeightTileOffset(kReqOffset, 0, kHidden, 400000);
  constexpr uint64_t kExpectedSyntheticCol =
      kExpectedReqOffset + 400000ULL * optiling::SGEMMV_SHRINK_TILE_LENGTH;
  static_assert(kSyntheticColTile == kExpectedSyntheticCol,
                "synthetic col tile term wrapped 32-bit");

  // Runtime checks through volatile inputs so sanitizers exercise actual
  // codegen.
  volatile uint32_t vHidden = kHidden;
  volatile uint32_t vRank = kRank;
  volatile uint32_t vSlices = kSlices;
  volatile uint32_t vAdapter = kAdapterIdx;
  volatile uint32_t vReachHidden = kReachHidden;
  volatile uint32_t vReachRank = kReachRank;
  volatile uint32_t vReachSlices = kReachSlices;
  const uint64_t rtSingleLen =
      optiling::ComputeSingleLoRAWeightLen(vHidden, vRank, vSlices);
  const uint64_t rtReqOffset = optiling::ComputeReqLoRAWeightOffset(
      vAdapter, rtSingleLen, 2, vRank, vHidden);
  const uint64_t rtTileOffset =
      optiling::ComputeWeightTileOffset(rtReqOffset, 63, vHidden, 0);
  const uint64_t rtReachSingleLen = optiling::ComputeSingleLoRAWeightLen(
      vReachHidden, vReachRank, vReachSlices);
  const uint64_t rtReachReqOffset = optiling::ComputeReqLoRAWeightOffset(
      1, rtReachSingleLen, 1, vReachRank, vReachHidden);
  const uint64_t rtReachTileOffset =
      optiling::ComputeWeightTileOffset(rtReachReqOffset, 63, vReachHidden, 1);
  const uint64_t rtSyntheticCol =
      optiling::ComputeWeightTileOffset(rtReqOffset, 0, vHidden, 400000);

  bool ok = true;
  ok &= CheckEqual("rtSingleLen", rtSingleLen, kSingleLen);
  ok &= CheckEqual("rtReqOffset", rtReqOffset, kExpectedReqOffset);
  ok &= CheckEqual("rtTileOffset", rtTileOffset, kExpectedTileOffset);
  ok &= CheckEqual("rtReachSingleLen", rtReachSingleLen, kReachSingleLen);
  ok &= CheckEqual("rtReachReqOffset", rtReachReqOffset, kReachReqOffset);
  ok &= CheckEqual("rtReachTileOffset", rtReachTileOffset, kReachTileOffset);
  ok &= CheckEqual("rtSyntheticCol", rtSyntheticCol, kExpectedSyntheticCol);
  if (rtReqOffset <= kMaxU32 ||
      rtReqOffset == static_cast<uint32_t>(rtReqOffset)) {
    return 1;
  }

  // Launch-bound checks: ragged multi-slice coverage and 65535 blockDim cap.
  ok &= CheckLaunch("batch97_s3_aiv40", 97, 3, 40, true, 3, 99);
  ok &= CheckLaunch("batch97_s3_aiv48", 97, 3, 48, true, 3, 99);
  ok &= CheckLaunch("batch63_s2048_aiv40", 63, 2048, 40, true, 3, 43008);
  ok &= CheckLaunch("slices_65535_cap_ok", 63, 65535, 40, true, 63, 65535);
  ok &= CheckLaunch("slices_65536_cap_reject", 63, 65536, 40, false, 0, 0);
  ok &= CheckLaunch("slices_70000_cap_reject", 63, 70000, 40, false, 0, 0);
  if (!ok) {
    return 1;
  }

  std::cout << "test_sgemmv_shrink_offset OK: reqOffset=" << rtReqOffset
            << " reachTileOffset=" << rtReachTileOffset << "\n";
  return 0;
}
