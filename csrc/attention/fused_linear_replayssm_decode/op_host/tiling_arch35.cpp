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

    const auto &td = info.td;
    const uint32_t blockDim = std::min<uint32_t>(info.coreNumAiv, info.totalTasks);
    uint64_t tilingKey = 0UL;
    if (info.isKda) {
        tilingKey = td.stateIsBf16 ? 3UL : (td.ringIsBf16 ? 2UL : 4UL);
    } else if (td.stateIsBf16 != 0U) {
        tilingKey = 6UL;
    } else {
        tilingKey = td.ringIsBf16 ? 0UL : 5UL;
    }

    return detail::FinalizeTiling(context, info, blockDim, tilingKey, 0ULL);
}

IMPL_OP_OPTILING(SglFusedLinearReplayssmDecode).Tiling(TilingFunc);

}  // namespace optiling
