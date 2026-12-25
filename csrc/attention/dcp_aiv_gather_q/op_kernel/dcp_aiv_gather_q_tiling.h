#pragma once
#include <cstdint>
namespace optiling {
struct SglDcpAivGatherQTilingData {
    uint64_t nt, nh, rt, rh;
    uint32_t rows, peers, heads;
};
}  // namespace optiling
