// Licensed under the BSD 3-Clause License  (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "tiling_common.h"

namespace optiling {

namespace {
constexpr uint64_t kAicWorkspaceStrideBf16Bytes = 832ULL * 1024ULL;
constexpr uint64_t kAicWorkspaceStrideFp32Bytes = 1280ULL * 1024ULL;
}  // namespace

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    if (!context) {
        return ge::GRAPH_FAILED;
    }
    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    detail::BaseTilingInfo info;
    if (!detail::ParseBaseTiling(context, info, platform)) {
        return ge::GRAPH_FAILED;
    }

    auto &td = info.td;
    uint32_t blockDim = std::min<uint32_t>(info.coreNumAiv, info.totalTasks);
    uint64_t tilingKey = 0UL;
    uint64_t workspaceBytes = 0ULL;

    if (info.isKda) {
        if (td.stateIsBf16 != 0U && td.alignL > 16U) {
            td.vStep = std::min<uint32_t>(td.alignV, 32U);
        }
        tilingKey = td.stateIsBf16 ? 3UL : (td.ringIsBf16 ? 2UL : 4UL);
    } else if (info.totalTasks > info.coreNumAiv * 2U) {
        const uint32_t coreNumAic = std::max<uint32_t>(platform.GetCoreNumAic(), 1U);
        td.usedAicCores = std::min<uint32_t>(coreNumAic, info.totalTasks);
        if (td.stateIsBf16 != 0U) {
            td.aicWsStrideBytes = kAicWorkspaceStrideBf16Bytes;
            tilingKey = 1UL;
        } else {
            td.aicWsStrideBytes = kAicWorkspaceStrideFp32Bytes;
            tilingKey = td.ringIsBf16 ? 8UL : 7UL;
        }
        blockDim = td.usedAicCores;
        workspaceBytes = static_cast<uint64_t>(platform.GetLibApiWorkSpaceSize()) +
                         static_cast<uint64_t>(td.usedAicCores) * td.aicWsStrideBytes;
    } else if (td.stateIsBf16 != 0U) {
        tilingKey = 6UL;
    } else {
        tilingKey = td.ringIsBf16 ? 0UL : 5UL;
    }

    return detail::FinalizeTiling(context, info, blockDim, tilingKey, workspaceBytes);
}

IMPL_OP_OPTILING(SglFusedLinearReplayssmDecode).Tiling(TilingFunc);

}  // namespace optiling
