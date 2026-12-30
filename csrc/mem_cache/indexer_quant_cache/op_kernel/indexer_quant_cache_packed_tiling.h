// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

namespace optiling {
struct IndexerQuantCachePackedTilingData {
    uint32_t tokens;
    uint32_t pages;
    uint32_t rows;
    uint32_t policy;
};
} // namespace optiling

namespace indexer_cache {
constexpr uint32_t kInt8Tile = 128;
constexpr uint32_t kInt8Group = 32;
constexpr uint32_t kFp8Tile = 320;
constexpr uint32_t kPageSize = 128;
constexpr uint32_t kFp8Group = 32;
} // namespace indexer_cache
