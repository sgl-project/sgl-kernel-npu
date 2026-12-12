// Host unit test of the pure layout / scheduling helpers of mega_moe_a3.
// Build and run (no NPU needed):
//   clang++ -std=c++17 -I ../../../csrc/moe/mega_moe_a3/op_kernel
//   test_layout.cpp -o /tmp/test_layout && /tmp/test_layout
#include <cassert>
#include <cstdio>
#include <vector>

#include "mega_moe_a3_layout.h"

using namespace mega_moe_a3;

static void TestWindowLayout() {
  // GLM-5.3-flash decode: 96 padded tokens, EP16, top-8, hidden 4096, 288
  // experts.
  const WindowLayout w =
      ComputeWindowLayout(96, 16, 8, 4096, 288, 200 * 1024 * 1024);
  assert(w.maxRecvRows == 96 * 16 * 8);
  assert(w.fits);
  assert(w.offA == kHeadReserved);
  assert(w.offScaleA ==
         w.offA + w.maxRecvRows * 4096); // already 512-byte aligned
  assert(w.offMetaA == w.offScaleA + w.maxRecvRows * 4);
  assert(w.offD == w.offMetaA + w.maxRecvRows * 4);
  assert(w.offCounts == w.offD + 96 * 8 * 4096 * 2);
  assert(w.end == w.offFlags + 3 * kFlagStride);
  assert(w.end + kTailReserved <= 200 * 1024 * 1024);
  std::printf("window: end=%lld MB (%.1f), A=%.1f MB\n",
              static_cast<long long>(w.end), w.end / 1048576.0,
              w.maxRecvRows * 4096 / 1048576.0);
  // A too small window must be rejected instead of overflowing into the HCCL
  // tail.
  assert(!ComputeWindowLayout(96, 16, 8, 4096, 288, 32 * 1024 * 1024).fits);
}

static void TestWorkspaceLayout() {
  const WorkspaceLayout s =
      ComputeWorkspaceLayout(16, 18, 288, 4096, 2048, 96 * 16 * 8, 128);
  assert(s.rowBatch == kMaxRowBatch); // 12288 rows do not fit one batch
  assert(s.total == s.y + s.rowBatch * 4096 * 2);
  const WorkspaceLayout small =
      ComputeWorkspaceLayout(4, 8, 32, 512, 512, 16 * 4 * 2, 128);
  assert(small.rowBatch ==
         128); // fewer rows than one M-tile still reserve one tile
  std::printf("workspace: %.1f MB\n", s.total / 1048576.0);
}

static void TestUnitsAndBatches() {
  // 3 local experts, 4 source ranks: counts[s][e]
  std::vector<int32_t> cnt = {
      1, 0,   130, // source 0
      2, 200, 0,   // source 1
      0, 5,   0,   // source 2
      0, 0,   0,   // source 3
  };
  const int32_t P = 4;
  const int32_t E = 3;
  int32_t m[3] = {0, 0, 0};
  int32_t rowBase[3] = {0, 0, 0};
  ExpertTotals(cnt.data(), P, E, m, rowBase);
  assert((m[0] == 3) && (m[1] == 205) && (m[2] == 130));
  assert((rowBase[0] == 0) && (rowBase[1] == 3) && (rowBase[2] == 208));

  std::vector<Unit> units(MaxUnits(E, 10000));
  const int32_t n = BuildUnits(m, rowBase, E, units.data(),
                               static_cast<int32_t>(units.size()));
  assert(n == 1 + 2 + 2);
  // expert 0: one tile of 3 rows at window row 0
  assert(units[0].expert == 0 && units[0].mtile == 0 && units[0].rows == 3 &&
         units[0].srcRow == 0);
  // expert 1: tiles of 128 and 77 rows starting at window row 3
  assert(units[1].expert == 1 && units[1].rows == 128 && units[1].srcRow == 3);
  assert(units[2].expert == 1 && units[2].mtile == 1 && units[2].rows == 77 &&
         units[2].srcRow == 131);
  // expert 2: tiles of 128 and 2 rows starting at window row 208
  assert(units[3].expert == 2 && units[3].rows == 128 &&
         units[3].srcRow == 208);
  assert(units[4].expert == 2 && units[4].rows == 2 && units[4].srcRow == 336);

  std::vector<int32_t> batchEnd(16);
  // All 338 rows fit one 2048-row batch.
  assert(BuildBatches(units.data(), n, 2048, batchEnd.data(), 16) == 1 &&
         batchEnd[0] == n);
  // With a 300-row budget the 128+77+128 tiles overflow, so expert 2 opens a
  // second batch.
  assert(BuildBatches(units.data(), n, 300, batchEnd.data(), 16) == 2 &&
         batchEnd[0] == 3 && batchEnd[1] == n);
  // A unit never splits across batches even when the budget is smaller than one
  // tile.
  assert(BuildBatches(units.data(), n, 128, batchEnd.data(), 16) == 5);
  assert(RowsBefore(units.data(), 0, 2) == 131);

  // Row 0..2 of expert 0 come from sources 0 and 1; row 2 is the second row of
  // source 1.
  assert(RowSource(cnt.data(), P, E, 0, 0) == 0);
  assert(RowSource(cnt.data(), P, E, 0, 1) == 1);
  assert(RowSource(cnt.data(), P, E, 1, 199) == 1);
  assert(RowSource(cnt.data(), P, E, 1, 200) == 2);
  // A rank without any received row produces no unit and no batch.
  int32_t zero[3] = {0, 0, 0};
  int32_t zeroBase[3] = {0, 0, 0};
  assert(BuildUnits(zero, zeroBase, E, units.data(),
                    static_cast<int32_t>(units.size())) == 0);
  assert(BuildBatches(units.data(), 0, 2048, batchEnd.data(), 16) == 0);
}

int main() {
  TestWindowLayout();
  TestWorkspaceLayout();
  TestUnitsAndBatches();
  std::printf("mega_moe_a3 layout tests passed\n");
  return 0;
}
