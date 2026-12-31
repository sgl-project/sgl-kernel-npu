// BSD 3-Clause License
// Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.

#ifndef SGL_KERNEL_NPU_SGEMMV_SHRINK_TILING_H
#define SGL_KERNEL_NPU_SGEMMV_SHRINK_TILING_H

#include <cstdint>

#ifdef __CCE__
#define SGEMMV_SHRINK_HOST_DEVICE __forceinline__[host, aicore]
#else
#define SGEMMV_SHRINK_HOST_DEVICE
#endif

namespace optiling {

// Field order follows the legacy Kernel Init argument order so the Host and
// device sides can be compared one-to-one.
struct SglSgemmvShrinkTilingData {
    uint32_t loraIndicesSize;
    uint32_t seqLenSize;
    uint32_t loraRanksSize;
    uint32_t loraScalesSize;
    uint32_t batchSize;
    uint32_t numTokensPerCore;
    uint32_t inputHiddenDim;
    uint32_t maxLoRARank;
    uint32_t slicesCount;
};
static_assert(sizeof(SglSgemmvShrinkTilingData) == 9 * sizeof(uint32_t),
              "Host and Kernel must share the nine-field tiling layout");

static constexpr uint64_t SGEMMV_SHRINK_TILE_LENGTH = 11776;
static constexpr uint64_t SGEMMV_SHRINK_MAX_BLOCK_DIM = 65535;

SGEMMV_SHRINK_HOST_DEVICE constexpr uint64_t ComputeSingleLoRAWeightLen(uint32_t inputHiddenDim, uint32_t maxLoRARank,
                                                                        uint32_t slicesCount)
{
    return static_cast<uint64_t>(inputHiddenDim) * maxLoRARank * slicesCount;
}

SGEMMV_SHRINK_HOST_DEVICE constexpr uint64_t ComputeReqLoRAWeightOffset(uint32_t reqLoRAIndex,
                                                                        uint64_t singleLoRAWeightLen, uint32_t reqSlice,
                                                                        uint32_t reqLoRARank, uint32_t inputHiddenDim)
{
    return static_cast<uint64_t>(reqLoRAIndex) * singleLoRAWeightLen +
           static_cast<uint64_t>(reqSlice) * reqLoRARank * inputHiddenDim;
}

SGEMMV_SHRINK_HOST_DEVICE constexpr uint64_t ComputeWeightTileOffset(uint64_t reqLoRAWeightOffset, uint32_t rowIdx,
                                                                     uint32_t inputHiddenDim, uint32_t colIdx,
                                                                     uint64_t tileLength = SGEMMV_SHRINK_TILE_LENGTH)
{
    return reqLoRAWeightOffset + static_cast<uint64_t>(rowIdx) * inputHiddenDim +
           static_cast<uint64_t>(colIdx) * tileLength;
}

SGEMMV_SHRINK_HOST_DEVICE constexpr bool ComputeSgemmvShrinkLaunch(uint64_t batchSize, uint64_t sliceCount,
                                                                   uint64_t aivNum, uint32_t &numTokensPerCoreOut,
                                                                   uint32_t &blockDimOut)
{
    if (batchSize == 0 || sliceCount == 0 || aivNum == 0 || batchSize > 0xFFFFFFFFULL) {
        return false;
    }
    const uint64_t sliceCap = SGEMMV_SHRINK_MAX_BLOCK_DIM / sliceCount;
    const uint64_t maxTokenGroups = aivNum < sliceCap ? aivNum : sliceCap;
    if (maxTokenGroups == 0) {
        return false;
    }
    const uint64_t numTokensPerCore = (batchSize + maxTokenGroups - 1) / maxTokenGroups;
    if (numTokensPerCore == 0) {
        return false;
    }
    const uint64_t tokenGroups = (batchSize + numTokensPerCore - 1) / numTokensPerCore;
    const uint64_t blockDim = tokenGroups * sliceCount;
    if (blockDim == 0 || blockDim > SGEMMV_SHRINK_MAX_BLOCK_DIM) {
        return false;
    }
    numTokensPerCoreOut = static_cast<uint32_t>(numTokensPerCore);
    blockDimOut = static_cast<uint32_t>(blockDim);
    return true;
}

}  // namespace optiling

#undef SGEMMV_SHRINK_HOST_DEVICE

#endif  // SGL_KERNEL_NPU_SGEMMV_SHRINK_TILING_H
