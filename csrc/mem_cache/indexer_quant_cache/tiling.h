// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "op_kernel/indexer_quant_cache_packed_tiling.h"

namespace indexer_cache {
struct Plan {
    uint32_t blocks;
    uint32_t rows;
};

constexpr uint32_t CeilDiv(uint32_t value, uint32_t divisor)
{
    return value / divisor + (value % divisor != 0);
}

// Share wave balancing, rounding and the active-core limit. The default
// threshold belongs to the architecture and stays independent of the hint.
template <uint32_t MaxRows, uint32_t Group>
constexpr Plan MakePlan(uint32_t n, uint32_t cores, bool preferGrouped, uint32_t defaultThreshold)
{
    static_assert(Group > 0 && MaxRows >= Group && MaxRows % Group == 0);
    if (!n || !cores) return {0, 0};
    const auto waves = CeilDiv(CeilDiv(n, cores), MaxRows);
    uint32_t rows = CeilDiv(CeilDiv(n, cores), waves);
    if (n >= defaultThreshold || (preferGrouped && n >= Group)) {
        rows = CeilDiv(rows, Group) * Group;
    }
    const auto blocks = CeilDiv(n, rows);
    return {blocks < cores ? blocks : cores, rows};
}

constexpr Plan Int8Tiling(uint32_t n, uint32_t cores, bool preferGrouped)
{
    return MakePlan<kInt8Tile, kInt8Group>(n, cores, preferGrouped, cores * kInt8Group / 2);
}

template <uint32_t Group>
constexpr Plan Fp8Tiling(uint32_t n, uint32_t cores, bool preferGrouped)
{
    static_assert(Group >= 8 && Group <= kPageSize && kPageSize % Group == 0);
    // Legacy FP8 grouping starts at one page or more than two rows per core.
    const auto threshold = 2 * cores + 1;
    return MakePlan<kFp8Tile / Group * Group, Group>(
        n, cores, preferGrouped, threshold < kPageSize ? threshold : kPageSize);
}
} // namespace indexer_cache
