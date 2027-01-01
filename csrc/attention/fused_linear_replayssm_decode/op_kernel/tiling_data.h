// Licensed under the BSD 3-Clause License  (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include <cstdint>

namespace optiling {

#pragma pack(push, 8)
struct alignas(8) SglFusedLinearReplayssmDecodeTilingData {
    uint32_t b;
    uint32_t h;
    uint32_t hv;
    uint32_t k;
    uint32_t v;
    uint32_t maxCacheLen;
    uint32_t alignK;
    uint32_t alignV;
    uint32_t alignL;
    uint32_t alignHV;
    uint32_t vStep;
    uint32_t hasForceFlush;
    uint32_t useQkL2Norm;
    uint32_t dtBiasIsBf16;
    uint32_t stateIsBf16;
    float scale;
    uint32_t usedAicCores;
    uint32_t ringIsBf16;
    uint64_t aicWsStrideBytes;
    uint32_t isKda;
    uint32_t useLowerBound;
    float lowerBound;
    uint32_t pad1;
    uint64_t stateSlotStride;
};
#pragma pack(pop)

static_assert(sizeof(SglFusedLinearReplayssmDecodeTilingData) == 104,
              "SglFusedLinearReplayssmDecodeTilingData size must be 104 bytes");
static_assert(sizeof(SglFusedLinearReplayssmDecodeTilingData) % 8 == 0,
              "SglFusedLinearReplayssmDecodeTilingData must be 8-byte aligned");

}  // namespace optiling
