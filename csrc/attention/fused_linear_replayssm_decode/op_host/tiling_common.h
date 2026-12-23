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

#include "../op_kernel/tiling_data.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include <algorithm>
#include <cstring>

namespace optiling::detail {

constexpr uint32_t AlignUpU32(uint32_t x, uint32_t align)
{
    return ((x + align - 1U) / align) * align;
}

struct BaseTilingInfo {
    SglFusedLinearReplayssmDecodeTilingData td{};
    size_t *workspace = nullptr;
    gert::TilingData *raw = nullptr;
    uint32_t totalTasks = 1U;
    uint32_t coreNumAiv = 1U;
    bool isKda = false;
};

inline bool ParseBaseTiling(gert::TilingContext *context, BaseTilingInfo &info,
                            platform_ascendc::PlatformAscendC &platform)
{
    if (!context) {
        return false;
    }
    const auto *mixQkvShape = context->GetInputShape(0);
    const auto *dtBiasDesc = context->GetInputDesc(4);
    const auto *stateDesc = context->GetInputDesc(5);
    const auto *stateShape = context->GetInputShape(5);
    const auto *dCacheDesc = context->GetInputDesc(6);
    const auto *dCacheShape = context->GetInputShape(6);
    const auto *kCacheShape = context->GetInputShape(7);
    const auto *attrs = context->GetAttrs();
    if (!mixQkvShape || !dtBiasDesc || !stateDesc || !stateShape || !dCacheDesc || !dCacheShape || !kCacheShape ||
        !attrs) {
        return false;
    }

    const auto &mixDim = mixQkvShape->GetStorageShape();
    const auto &stateDim = stateShape->GetStorageShape();
    const auto &dDim = dCacheShape->GetStorageShape();
    const auto &kDim = kCacheShape->GetStorageShape();
    if (mixDim.GetDimNum() != 2 || stateDim.GetDimNum() != 4 || dDim.GetDimNum() != 4 || kDim.GetDimNum() != 4) {
        return false;
    }
    const uint32_t b = static_cast<uint32_t>(mixDim.GetDim(0));
    const uint32_t h = static_cast<uint32_t>(kDim.GetDim(1));
    const uint32_t hv = static_cast<uint32_t>(stateDim.GetDim(1));
    const uint32_t v = static_cast<uint32_t>(stateDim.GetDim(2));
    const uint32_t k = static_cast<uint32_t>(stateDim.GetDim(3));
    const uint32_t maxCacheLen = static_cast<uint32_t>(dDim.GetDim(2));
    if (h == 0 || hv == 0 || (hv % h) != 0 || v == 0 || (k != 64U && k != 128U) || maxCacheLen == 0 || v > 128U ||
        hv > 256U || maxCacheLen > 32U) {
        return false;
    }

    const float *scalePtr = attrs->GetAttrPointer<float>(0);
    const bool *l2NormPtr = attrs->GetAttrPointer<bool>(1);
    const bool *isKdaPtr = attrs->GetAttrPointer<bool>(2);
    const bool *useLowerBoundPtr = attrs->GetAttrPointer<bool>(3);
    const float *lowerBoundPtr = attrs->GetAttrPointer<float>(4);
    const int64_t *slotStridePtr = attrs->GetAttrPointer<int64_t>(5);
    if (!scalePtr || !l2NormPtr) {
        return false;
    }

    info.workspace = context->GetWorkspaceSizes(1);
    info.raw = context->GetRawTilingData();
    if (!info.workspace || !info.raw || info.raw->GetCapacity() < sizeof(SglFusedLinearReplayssmDecodeTilingData)) {
        return false;
    }

    const bool isKda = (isKdaPtr != nullptr) && (*isKdaPtr);
    const bool useLowerBound = (useLowerBoundPtr != nullptr) && (*useLowerBoundPtr);
    const uint32_t stateIsBf16 = (stateDesc->GetDataType() == ge::DT_BF16) ? 1U : 0U;
    const uint32_t ringIsBf16 = (dCacheDesc->GetDataType() == ge::DT_BF16) ? 1U : 0U;
    const uint64_t defaultSlotStride = static_cast<uint64_t>(hv) * v * k;

    auto &td = info.td;
    td = SglFusedLinearReplayssmDecodeTilingData{};
    td.b = b;
    td.h = h;
    td.hv = hv;
    td.k = k;
    td.v = v;
    td.maxCacheLen = maxCacheLen;
    td.alignK = k;
    td.alignV = AlignUpU32(v, 16U);
    td.alignL = AlignUpU32(maxCacheLen, 16U);
    td.alignHV = AlignUpU32(hv, 16U);
    td.vStep = std::min<uint32_t>(td.alignV, 64U);
    td.hasForceFlush = (context->GetOptionalInputTensor(11) != nullptr) ? 1U : 0U;
    td.useQkL2Norm = (*l2NormPtr) ? 1U : 0U;
    td.dtBiasIsBf16 = (dtBiasDesc->GetDataType() == ge::DT_BF16) ? 1U : 0U;
    td.stateIsBf16 = stateIsBf16;
    td.ringIsBf16 = ringIsBf16;
    td.scale = *scalePtr;
    td.isKda = isKda ? 1U : 0U;
    td.useLowerBound = useLowerBound ? 1U : 0U;
    td.lowerBound = (lowerBoundPtr != nullptr) ? (*lowerBoundPtr) : 0.0f;
    td.stateSlotStride =
        (slotStridePtr != nullptr && *slotStridePtr > 0) ? static_cast<uint64_t>(*slotStridePtr) : defaultSlotStride;

    info.isKda = isKda;
    info.totalTasks = std::max<uint32_t>(b * hv, 1U);
    info.coreNumAiv = std::max<uint32_t>(platform.GetCoreNumAiv(), 1U);
    return true;
}

inline ge::graphStatus FinalizeTiling(gert::TilingContext *context, const BaseTilingInfo &info, uint32_t blockDim,
                                      uint64_t tilingKey, uint64_t workspaceBytes)
{
    std::memcpy(info.raw->GetData(), &info.td, sizeof(info.td));
    info.raw->SetDataSize(sizeof(info.td));
    info.workspace[0] = static_cast<size_t>(workspaceBytes);
    context->SetBlockDim(blockDim);
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling::detail
