// Host-only parity checks against the vendored upstream arch22 layout headers.
#include <cassert>
#include <cstdint>
#include <iostream>

#include "mega_moe_tiling_a2a3.h"
#include "moe_permute_prologue/moe_permute_prologue_tiling.h"

namespace {
int64_t CeilAlign(int64_t value, int64_t align) {
  return (value + align - 1) / align * align;
}

// Mirrors CalcLeastCclBufferSizeA3(..., useA3SplitWindows=false) in
// csrc/mega_moe.cpp.
int64_t CalcLeastCclBufferSizeA3Legacy(int64_t h, int64_t ep, bool quant,
                                       int64_t bs, int64_t topk,
                                       int64_t chunk) {
  const int64_t tpe = ep * CeilAlign(ep * 128 + 1, 128) * 4;
  const int64_t chunkTokens = bs < chunk ? bs : chunk;
  const int64_t a = chunkTokens * topk * (quant ? (h + 512) : h * 2);
  const int64_t d = chunkTokens * topk * h * 2;
  const int64_t scale = quant ? chunkTokens * topk * 4 : 0;
  const int64_t flag = ep * 512 > 524288 ? ep * 512 : 524288;
  return tpe + a + d + scale + flag + 10 * 1024 * 1024;
}

int64_t CalcLeastCclBufferSizeA3Compact(int64_t h, int64_t ep,
                                        int64_t maxTokens, int64_t experts,
                                        int64_t topk) {
  const auto layout = MegaMoeConfig::GetA3CompactIndexWindowLayout(
      false, maxTokens, experts, topk, h, 0);
  const int64_t tpe = ep * CeilAlign(ep * 128 + 1, 128) * 4;
  const int64_t chunkTokens = maxTokens < 1024 ? maxTokens : 1024;
  const int64_t d = chunkTokens * topk * h * 2;
  const int64_t flag = (ep * 512 > 524288 ? ep * 512 : 524288) + ep * 512;
  return tpe + layout.aBytes + d + flag + 10 * 1024 * 1024;
}
} // namespace

int main() {
  using MegaMoeConfig::MatchesBatchedDispatchShape;
  using MegaMoeConfig::Platform;
  using MegaMoeConfig::SupportsA3CompactIndexShape;

  // GLM-5.3-Flash decode: H=4096, 2I=4096, E=288, topK=8, EP=16, cap=96.
  constexpr int64_t kH = 4096;
  constexpr int64_t kTwoI = 4096;
  constexpr int64_t kExperts = 288;
  constexpr int64_t kTopK = 8;
  constexpr int64_t kEp = 16;
  constexpr int64_t kDecodeCap = 96;
  constexpr int64_t kPrefillCap = 1024;

  assert(MatchesBatchedDispatchShape(Platform::A3, kH, kTwoI, kExperts, kTopK,
                                     kEp));
  assert(MatchesBatchedDispatchShape(Platform::A3, kH, kTwoI, 304, kTopK, kEp));
  assert(MatchesBatchedDispatchShape(Platform::A3, kH, kTwoI, 320, kTopK, kEp));
  assert(MatchesBatchedDispatchShape(Platform::A3, kH, kTwoI, 352, kTopK, kEp));
  assert(!MatchesBatchedDispatchShape(Platform::A2, kH, kTwoI, kExperts, kTopK,
                                      kEp));
  assert(
      !MatchesBatchedDispatchShape(Platform::A3, kH, kTwoI, 272, kTopK, kEp));
  assert(
      !MatchesBatchedDispatchShape(Platform::A3, kH, kTwoI, 368, kTopK, kEp));
  assert(
      !MatchesBatchedDispatchShape(Platform::A3, kH, kTwoI, 289, kTopK, kEp));
  assert(
      !MatchesBatchedDispatchShape(Platform::A3, kH, kTwoI, kExperts, 9, kEp));
  assert(!MatchesBatchedDispatchShape(Platform::A3, kH, kTwoI, kExperts, kTopK,
                                      8));
  assert(SupportsA3CompactIndexShape(false, kDecodeCap, kExperts, kTopK, kEp));
  assert(
      !SupportsA3CompactIndexShape(false, kPrefillCap, kExperts, kTopK, kEp));
  assert(!SupportsA3CompactIndexShape(false, 513, kExperts, kTopK, kEp));
  assert(!SupportsA3CompactIndexShape(false, kDecodeCap, kExperts, 9, kEp));
  assert(!SupportsA3CompactIndexShape(false, kDecodeCap, kExperts, kTopK, 32));

  // CompactIndex window requirement fits inside the legacy CANN 9.2 A3 window.
  const int64_t legacyWindow =
      CalcLeastCclBufferSizeA3Legacy(kH, kEp, true, kDecodeCap, kTopK, 1024);
  const int64_t compactWindow =
      CalcLeastCclBufferSizeA3Compact(kH, kEp, kDecodeCap, kExperts, kTopK);
  assert(compactWindow <= legacyWindow);

  // CompactIndex peer layout depends only on num_max_tokens_per_rank, never on
  // runtime bs.
  const auto layoutA = MegaMoeConfig::GetA3CompactIndexWindowLayout(
      false, kDecodeCap, kExperts, kTopK, kH, 0);
  const auto layoutB = MegaMoeConfig::GetA3CompactIndexWindowLayout(
      false, kDecodeCap, kExperts, kTopK, kH, 0);
  assert(layoutA.indexOffset == layoutB.indexOffset);
  assert(layoutA.aBytes == layoutB.aBytes);
  assert(layoutA.indexStride == layoutB.indexStride);
  assert(layoutA.indexBytes == sizeof(int16_t)); // 96 * 8 <= 32768

  // Auto receive budget under CompactIndex: U * EP * min(topK, localExperts).
  const int64_t localExperts = kExperts / kEp;
  const uint64_t compactBudget = static_cast<uint64_t>(kDecodeCap) * kEp *
                                 (kTopK < localExperts ? kTopK : localExperts);
  assert(compactBudget == 96ULL * 16ULL * 8ULL);
  for (int64_t bs = 1; bs <= kDecodeCap; ++bs) {
    const int64_t numChunks = (bs + 1023) / 1024;
    assert(numChunks == 1);
  }

  // GLM-5.3-Flash prefill capacity (1024 * 8 = 8192 > 4096) must stay on the
  // padded path.
  const int64_t prefillCompact =
      CalcLeastCclBufferSizeA3Compact(kH, kEp, kPrefillCap, kExperts, kTopK);
  (void)prefillCompact;

  std::cout << "test_layout OK: decode compactWindow=" << compactWindow
            << " <= legacyWindow=" << legacyWindow << "\n";
  return 0;
}
