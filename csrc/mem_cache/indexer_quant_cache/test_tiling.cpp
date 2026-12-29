// SPDX-License-Identifier: Apache-2.0
// g++ -std=c++17 -O2 test_tiling.cpp -o test_tiling && ./test_tiling
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include "tiling.h"

using indexer_cache::Fp8Tiling;
using indexer_cache::Int8Tiling;
using indexer_cache::Plan;

static_assert(Int8Tiling(128, 40, false).rows == 4);
static_assert(Int8Tiling(128, 40, true).blocks == 4);
static_assert(Fp8Tiling<32>(127, 64, false).rows == 2);
static_assert(Fp8Tiling<32>(128, 64, false).rows == 32);

template <bool Int8, uint32_t Group>
void Check(uint32_t n, uint32_t cores)
{
    constexpr uint32_t limit = Int8 ? 128 : (320 / Group) * Group;
    // Independent, widened version of the two original launch formulas.
    uint64_t rows = 0;
    if (n && cores) {
        const uint64_t capacity = uint64_t(cores) * limit;
        const uint64_t waves = (n + capacity - 1) / capacity;
        const uint64_t tiles = waves * cores;
        rows = (n + tiles - 1) / tiles;
        if (Int8 ? n >= cores * 16 : (n >= 128 || rows > 2)) {
            rows = (rows + Group - 1) / Group * Group;
        }
    }
    for (bool hint : {false, true}) {
        const Plan plan = Int8 ? Int8Tiling(n, cores, hint) : Fp8Tiling<Group>(n, cores, hint);
        const uint64_t expected = hint && n >= Group ? (rows + Group - 1) / Group * Group : rows;
        const uint64_t blocks = expected ? std::min<uint64_t>(cores, (n + expected - 1) / expected) : 0;
        if (plan.rows != expected || plan.blocks != blocks || plan.rows > limit || plan.blocks > cores) {
            std::cerr << (Int8 ? "INT8" : "FP8") << " group=" << Group << " n=" << n
                      << " cores=" << cores << " hint=" << hint << " got blocks,rows="
                      << plan.blocks << ',' << plan.rows << " expected=" << blocks << ',' << expected << '\n';
            std::exit(EXIT_FAILURE);
        }
    }
}

int main()
{
    for (uint32_t cores : {0u, 1u, 16u, 40u, 48u, 56u, 64u, 128u}) {
        auto test = [cores](uint32_t n) {
            Check<true, 32>(n, cores);
            Check<false, 8>(n, cores);
            Check<false, 16>(n, cores);
            Check<false, 32>(n, cores);
            Check<false, 64>(n, cores);
            Check<false, 128>(n, cores);
        };
        for (uint32_t n = 0; n <= 16385; ++n) test(n);
        for (uint32_t tile : {128u, 256u, 320u}) {
            for (uint32_t waves : {1u, 2u, 7u}) {
                const uint32_t end = cores * tile * waves;
                if (end) test(end - 1);
                test(end);
                test(end + 1);
            }
        }
        test(0x7fffffffu);
    }
    std::cout << "INT8 and FP8 tiling checks passed\n";
}
