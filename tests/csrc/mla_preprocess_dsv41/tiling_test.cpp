// Standalone host test. Does not require Ascend hardware or CANN.
#include "csrc/attention/mla_preprocess_dsv41/op_host/mla_preprocess_dsv41_tiling.h"
#include <cassert>
#include <cstdio>
#include <cstring>
#include <type_traits>
#include <vector>

using namespace Dsv41;

static void CheckProjection(Projection p, uint32_t m, uint32_t n, uint32_t k,
                            uint32_t blocks, uint32_t first, bool quant) {
  const uint32_t c0 = quant ? 32 : 16;
  const uint32_t bytes = quant ? 1 : 2;
  const uint32_t baseK = quant ? 256 : 128;
  const uint32_t padded = CeilDiv(m, 16) * 16;
  assert(p.kL1 && k % p.kL1 == 0 && p.kL1 % baseK == 0);
  assert(p.span && p.span % c0 == 0 && first < blocks);
  assert(padded * p.kL1 * bytes <= 128 * 1024);
  assert(padded * baseK * bytes <= 32 * 1024);
  std::vector<unsigned> seen(n / c0);
  for (uint32_t core = 0; core < blocks; ++core) {
    uint32_t id = (core + blocks - first) % blocks;
    for (uint32_t start = id * p.span; start < n; start += p.span * blocks) {
      uint32_t end = std::min(n, start + p.span);
      for (uint32_t col = start; col < end; col += MaxCols) {
        uint32_t count = std::min(end - col, MaxCols);
        assert(count % c0 == 0 && col % c0 == 0);
        assert(count * p.kL1 * bytes <= 128 * 1024);
        assert(count * baseK * bytes <= 32 * 1024);
        assert(count * padded * 4 <= 64 * 1024);
        for (uint32_t i = col; i < col + count; i += c0) {
          ++seen[i / c0];
        }
      }
    }
  }
  for (auto visits : seen) {
    assert(visits == 1);
  }
}

static void Check(uint32_t rows, uint32_t heads, uint32_t blocks, bool quant,
                  bool dynamic) {
  auto t = MakeTiling(rows, heads, blocks, quant, dynamic);
  assert(t.tileRows == (dynamic ? std::min(rows, 128U) : 32U));
  assert(t.firstRows == std::min(rows, t.tileRows));
  assert(t.kvFirst == CeilDiv(Rank, t.qa.span) % blocks);
  if (!dynamic) {
    assert(t.qa.span == 128 && t.kv.span == 128 && t.qb.span == 128);
    assert(t.qa.kL1 == 512 && t.kv.kL1 == 512 && t.qb.kL1 == 256);
  }
  CheckProjection(t.qa, t.tileRows, Rank, Hidden, blocks, 0, false);
  CheckProjection(t.kv, t.tileRows, Dim, Hidden, blocks, t.kvFirst, false);
  CheckProjection(t.qb, t.tileRows, heads * Dim, Rank, blocks, 0, quant);
  assert(t.kvOffset == t.tileRows * Rank * 2);
  assert(t.quantOffset == t.kvOffset + t.tileRows * Dim * 2);
  assert(t.scaleOffset == t.quantOffset + t.tileRows * Rank);
  assert(t.accOffset == t.scaleOffset + t.tileRows * 32);
  assert((t.kvOffset | t.scaleOffset | t.quantOffset | t.accOffset) % 32 == 0);
  assert(t.workspaceBytes ==
         (quant ? t.accOffset + t.tileRows * heads * Dim * 4 : t.quantOffset));
  for (uint32_t base = 0; base < rows; base += t.tileRows) {
    auto live = std::min(rows - base, t.tileRows);
    assert(live * Dim * 2 + t.kvOffset <= t.workspaceBytes);
    if (quant) {
      assert(t.accOffset + live * heads * Dim * 4 <= t.workspaceBytes);
    }
  }
}

static void CheckCompact() {
  static_assert(std::is_trivial_v<CompactConfig> &&
                std::is_standard_layout_v<CompactConfig>);
  static_assert(sizeof(CompactConfig) == 64);
  static_assert(sizeof(MlaPreprocessDsv41TilingData) == 29 * sizeof(uint32_t));
  unsigned tested = 0;
  for (uint32_t heads = 1; heads <= 64; ++heads) {
    const auto limit = UINT32_MAX / std::max(Hidden, heads * Dim);
    for (uint32_t rows :
         {1U,   2U,   4U,   8U,   16U,  31U,  32U,   33U,   48U,
          64U,  95U,  96U,  97U,  127U, 128U, 129U,  144U,  192U,
          193U, 239U, 240U, 255U, 256U, 257U, 4096U, limit, UINT32_MAX}) {
      for (uint32_t blocks : {1U, 8U, 16U, 19U, 20U, 21U, 24U, 32U, 64U}) {
        for (uint32_t flags = 0; flags < 128; ++flags) {
          const bool quant = flags & 1U, dynamic = flags & 2U, nz = flags & 4U;
          const bool nzFirst = flags & 8U, joint = flags & 16U;
          const bool bf16Scale = flags & 32U, returnKv = flags & 64U;
          if ((!quant && (nz || bf16Scale)) || (nzFirst && joint)) {
            continue;
          }
          const MlaPreprocessDsv41TilingData cfg{
              rows,
              heads,
              blocks,
              returnKv ? UINT32_MAX : 1024U,
              quant ? 1e-6f : 1e-5f,
              joint,
              quant,
              nz,
              bf16Scale,
              returnKv,
              MakeTiling(rows, heads, blocks, quant, dynamic, nz, nzFirst)};
          const auto decoded = UnpackConfig(PackConfig(cfg));
          assert(std::memcmp(&cfg, &decoded, sizeof(cfg)) == 0);
          const bool specialized = nz && nzFirst && !returnKv;
          assert(TilingKey(decoded) == (specialized ? 1U : 0U));
          ++tested;
        }
      }
    }
  }
  std::printf("PASS %u compact tiling round trips and dispatch checks\n",
              tested);
}

// Isolate each selector bit, even when the host rejects the combination.
static void CheckTilingKey() {
  MlaPreprocessDsv41TilingData cfg{};
  cfg.quant = cfg.nz = cfg.tiling.nzFirst = 1;
  assert(TilingKey(cfg) == 1);
  for (auto *field :
       {&cfg.joint, &cfg.quant, &cfg.nz, &cfg.tiling.nzFirst, &cfg.returnKv}) {
    *field ^= 1U;
    assert(TilingKey(cfg) == 0);
    *field ^= 1U;
  }
}

static void CheckStages(unsigned blocks) {
  const unsigned aiv = 2 * blocks;
  struct StageCase {
    unsigned heads, first20, first24;
  };
  constexpr StageCase cases[] = {
      {8, 5, 6}, {16, 10, 6}, {32, 15, 18}, {64, 30, 30}};
  for (auto [heads, first20, first24] : cases) {
    for (unsigned rows = 1; rows <= 4096; ++rows) {
      const auto t = MakeTiling(rows, heads, blocks, true, true, true, true);
      assert(t.qa.span == 64 && t.kv.span == 32 && !t.kvFirst && t.nzFirst);
      assert(t.firstHeads == (blocks == 20 ? first20 : first24));
      const unsigned prefix = t.firstHeads * Dim;
      const unsigned span = prefix / blocks;
      assert(span * blocks == prefix && span % MaxCols == 0 &&
             span < t.qb.span);
      CheckProjection({span, t.qb.kL1}, t.tileRows, prefix, Rank, blocks, 0,
                      true);
      CheckProjection({t.qb.span - span, t.qb.kL1}, t.tileRows,
                      heads * Dim - prefix, Rank, blocks, 0, true);
      CheckProjection(t.qa, t.tileRows, Rank, Hidden, blocks, 0, false);
      CheckProjection(t.kv, t.tileRows, Dim, Hidden, blocks, 0, false);
      assert(t.preloadQbInput == (rows <= 96 || (rows > 128 && rows <= 192)));
      assert(t.firstRows > 0 && t.firstRows <= t.tileRows);
      assert(rows != 129 || t.firstRows == 64);
      assert(rows != 144 || t.firstRows == 80);
      assert(rows != 160 || t.firstRows == 80);
      assert(rows != 192 || t.firstRows == 96);
      assert(rows != 239 || t.firstRows == 112);
      assert(rows < 240 || t.firstRows == 128);
      if (heads == 32) {
        const unsigned twoHeadLimit = blocks == 20 ? 4 : 5;
        assert(t.batchHeads == (rows <= 2 ? 1 : rows <= twoHeadLimit ? 2 : 4));
        assert(t.pingPong == (rows > 32));
      }
      assert(!t.pingPong || t.batchHeads > 1);
      unsigned base = 0, loops = 0;
      while (base < rows) {
        const auto live =
            base ? std::min(rows - base, t.tileRows) : t.firstRows;
        assert(live && live <= MaxRows);
        if (t.batchHeads > 1 && (base == 0 || live < MaxRows)) {
          for (unsigned worker = 0; worker < aiv; ++worker) {
            unsigned lo = live * worker / aiv;
            unsigned hi = CeilDiv(live * (worker + 1), aiv);
            assert(lo < hi && hi <= live && hi - lo <= RowCapacity);
            for (unsigned count : {t.firstHeads, heads - t.firstHeads}) {
              unsigned start = live * count * worker / aiv;
              unsigned stop = live * count * (worker + 1) / aiv;
              assert(start >= lo * count && stop <= hi * count);
            }
          }
        }
        assert(!t.preloadQbInput ||
               CeilDiv(live, 16) * 16 * Rank <= L1PanelBytes);
        assert(t.accOffset + live * heads * Dim * 4 <= t.workspaceBytes);
        base += live;
        ++loops;
      }
      assert(base == rows && loops == CeilDiv(rows, MaxRows));
    }
  }
  std::printf("PASS AIC=%u AIV=%u, 16384 automatic plans\n", blocks, aiv);
}

int main() {
  CheckCompact();
  CheckTilingKey();
  unsigned tested = 0;
  for (unsigned rows : {1, 15, 16, 17, 31, 32, 33, 35, 63, 64, 65, 95, 96, 97,
                        127, 128, 129, 257, 1152})
    for (unsigned h = 1; h <= 64; ++h)
      for (unsigned b = 1; b <= 64; ++b)
        for (bool quant : {false, true})
          for (bool dynamic : {false, true}) {
            Check(rows, h, b, quant, dynamic);
            ++tested;
          }
  std::printf("PASS %u tiling cases\n", tested);
  CheckStages(20);
  CheckStages(24);
  for (auto fallback : {MakeTiling(129, 32, 20, true, false, true),
                        MakeTiling(129, 32, 20, true, true, false),
                        MakeTiling(129, 32, 21, true, true, true),
                        MakeTiling(129, 32, 24, true, false, true),
                        MakeTiling(129, 4, 20, true, true, true)}) {
    assert(!fallback.firstHeads && !fallback.preloadQbInput &&
           !fallback.pingPong);
    assert(fallback.firstRows == fallback.tileRows);
  }
  std::printf("PASS fallback paths\n");
}
