// Host stub of the CANN tiling struct; field subset used by mega_moe_a3.
#pragma once
#include <cstdint>
namespace AscendC {
namespace tiling {
struct TCubeTiling {
    int32_t usedCoreNum = 0;
    int32_t M = 0;
    int32_t N = 0;
    int32_t K = 0;
    int32_t baseM = 0;
    int32_t baseN = 0;
    int32_t baseK = 0;
    int32_t depthA1 = 0;
    int32_t depthB1 = 0;
    int32_t stepM = 0;
    int32_t stepN = 0;
    int32_t stepKa = 0;
    int32_t stepKb = 0;
    int32_t isBias = 0;
};
}  // namespace tiling
}  // namespace AscendC
