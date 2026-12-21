// BSD 3-Clause License
// Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.

#ifndef SGL_KERNEL_NPU_SGEMMV_EXPAND_TILING_H
#define SGL_KERNEL_NPU_SGEMMV_EXPAND_TILING_H

#include <cstdint>

#ifdef __CCE__
#define SGEMMV_EXPAND_HOST_DEVICE __forceinline__[host, aicore]
#else
#define SGEMMV_EXPAND_HOST_DEVICE
#endif

namespace optiling {

// Field order follows the legacy Kernel Init argument order so the Host and
// device sides can be compared one-to-one. sliceCount stays derived from
// sliceOffsetsSize - 1 in the Kernel, exactly as in the legacy implementation.
struct SglSgemmvExpandTilingData {
    uint32_t loraIndicesSize;
    uint32_t seqLenSize;
    uint32_t loraRanksSize;
    uint32_t sliceOffsetsSize;
    uint32_t batchSize;
    uint32_t numTokensPerCore;
    uint32_t maxLoRARank;
    uint32_t outputFullDim;
};
static_assert(sizeof(SglSgemmvExpandTilingData) == 8 * sizeof(uint32_t),
              "Host and Kernel must share the eight-field tiling layout");

static constexpr uint64_t SGEMMV_EXPAND_W_IN_TILE_NUM_ELEMENTS = 8192;
static constexpr uint64_t SGEMMV_EXPAND_Y_OUT_TILE_NUM_ELEMENTS = 4096;
static constexpr uint64_t SGEMMV_EXPAND_MAX_BLOCK_DIM = 65535;

SGEMMV_EXPAND_HOST_DEVICE constexpr uint64_t ComputeSingleLoRAWeightLen(uint32_t maxLoRARank, uint32_t outputFullDim)
{
    return static_cast<uint64_t>(maxLoRARank) * outputFullDim;
}

SGEMMV_EXPAND_HOST_DEVICE constexpr uint64_t ComputeReqLoRAWeightOffset(uint32_t reqLoRAIndex,
                                                                        uint64_t singleLoRAWeightLen,
                                                                        uint32_t sliceOffset, uint32_t maxLoRARank)
{
    return static_cast<uint64_t>(reqLoRAIndex) * singleLoRAWeightLen + static_cast<uint64_t>(sliceOffset) * maxLoRARank;
}

SGEMMV_EXPAND_HOST_DEVICE constexpr uint64_t
ComputeWeightTileOffset(uint64_t reqLoRAWeightOffset, uint32_t progress, uint32_t reqInternalLoRARank,
                        uint32_t maxLoRARank, uint64_t wInTileNumElements = SGEMMV_EXPAND_W_IN_TILE_NUM_ELEMENTS)
{
    return reqLoRAWeightOffset +
           static_cast<uint64_t>(progress) * (wInTileNumElements / reqInternalLoRARank) * maxLoRARank;
}

SGEMMV_EXPAND_HOST_DEVICE constexpr bool ComputeSgemmvExpandLaunch(uint64_t batchSize, uint64_t sliceCount,
                                                                   uint64_t aivNum, uint32_t &numTokensPerCoreOut,
                                                                   uint32_t &blockDimOut)
{
    if (batchSize == 0 || sliceCount == 0 || aivNum == 0 || batchSize > 0xFFFFFFFFULL) {
        return false;
    }
    const uint64_t sliceCap = SGEMMV_EXPAND_MAX_BLOCK_DIM / sliceCount;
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
    if (blockDim == 0 || blockDim > SGEMMV_EXPAND_MAX_BLOCK_DIM) {
        return false;
    }
    numTokensPerCoreOut = static_cast<uint32_t>(numTokensPerCore);
    blockDimOut = static_cast<uint32_t>(blockDim);
    return true;
}

}  // namespace optiling

#undef SGEMMV_EXPAND_HOST_DEVICE

#endif  // SGL_KERNEL_NPU_SGEMMV_EXPAND_TILING_H
