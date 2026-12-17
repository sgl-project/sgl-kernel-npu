#pragma once
#include <cstdint>
namespace optiling {
struct SglDcpAivGatherQTilingData {
    uint32_t rows, peers, nt, nh, rt, rh, heads;
};
}  // namespace optiling
