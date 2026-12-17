#pragma once
#include <cstdint>
namespace optiling {
struct SglDcpAivOutputReduceTilingData {
    uint32_t rows, peers, heads;
};
}  // namespace optiling
