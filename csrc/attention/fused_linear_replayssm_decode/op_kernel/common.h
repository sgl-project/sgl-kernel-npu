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

#include "tiling_data.h"
#include "kernel_operator.h"

namespace replayssm_kernel_common {

using namespace AscendC;

constexpr uint32_t kFp32PerBlock = 8U;
constexpr uint32_t kVecFloat = 64U;
constexpr float kL2NormEps = 1e-6f;
constexpr float kSoftplusThreshold = 20.0f;

__aicore__ inline uint32_t AlignUpU32(uint32_t x, uint32_t align)
{
    return ((x + align - 1U) / align) * align;
}

__aicore__ inline void DecodeWorkIdx(uint64_t workIdx, uint32_t B, uint32_t G, uint64_t &iN, uint32_t &iHv)
{
    const uint64_t groupIdx = workIdx / G;
    const uint32_t g = static_cast<uint32_t>(workIdx % G);
    const uint32_t iH = static_cast<uint32_t>(groupIdx / B);
    iN = groupIdx % B;
    iHv = iH * G + g;
}

__aicore__ inline bool ComputePartition(uint64_t totalWork, uint64_t workerIdx, uint64_t workerNum,
                                        uint64_t &startIdx, uint64_t &endIdx)
{
    if (workerIdx >= totalWork || workerNum == 0ULL) {
        return false;
    }
    const uint64_t base = totalWork / workerNum;
    const uint64_t rem = totalWork % workerNum;
    startIdx = workerIdx * base + (workerIdx < rem ? workerIdx : rem);
    const uint64_t count = base + (workerIdx < rem ? 1ULL : 0ULL);
    endIdx = startIdx + count;
    return count > 0ULL;
}

__aicore__ inline void DecodeWritePosAndFlush(int32_t wpRaw, uint32_t maxCacheLen, bool hasForceFlush,
                                              const GlobalTensor<int32_t> &forceFlushGm, uint64_t iN, uint32_t &wpU,
                                              bool &isFlush)
{
    wpU = (wpRaw > 0) ? ((static_cast<uint32_t>(wpRaw) <= maxCacheLen) ? static_cast<uint32_t>(wpRaw) : maxCacheLen)
                      : 0U;
    isFlush = (wpRaw >= static_cast<int32_t>(maxCacheLen - 1U));
    if (hasForceFlush && forceFlushGm.GetValue(iN) != 0) {
        isFlush = true;
    }
}

template <typename T>
__aicore__ inline void BindTensor(TBuf<TPosition::VECCALC> &buf, LocalTensor<T> &tensor, uint32_t elems,
                                  uint32_t &byteOffset, bool bind)
{
    if (bind) {
        tensor = buf.GetWithOffset<T>(elems, byteOffset);
    }
    byteOffset += ((elems * static_cast<uint32_t>(sizeof(T)) + 31U) & ~31U);
}

}  // namespace replayssm_kernel_common
