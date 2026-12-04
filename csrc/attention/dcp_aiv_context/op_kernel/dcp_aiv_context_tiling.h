#pragma once
#include <cstdint>
#include "kernel_tiling/kernel_tiling.h"
namespace optiling {
struct SglDcpAivContextTilingData {
    ::Mc2InitTiling mc2InitTiling;
    ::Mc2CcTiling mc2CcTiling;
    uint32_t rank, peers, capacity;
};
}  // namespace optiling
