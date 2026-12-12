// Licensed under the BSD 3-Clause License (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "../op_kernel/softfp8_w8a16_matmul_tiling.h"
#include "register/op_def_registry.h"
#include "sgl_operator_config.h"
#include "tiling/platform/platform_ascendc.h"

#include <algorithm>
#include <cstdint>
#include <limits>

namespace optiling {
namespace {

constexpr int64_t kBlockSize = 128;

uint64_t AlignUp512(uint64_t bytes)
{
    return (bytes + 511ULL) & ~511ULL;
}

uint32_t SelectFP8SplitK(int64_t m, int64_t n, int64_t k, int64_t tileN, uint32_t aicCoreNum)
{
    uint32_t nTiles = static_cast<uint32_t>((n + tileN - 1) / tileN);
    uint32_t kBlks = static_cast<uint32_t>((k + kBlockSize - 1) / kBlockSize);
    bool allowM = (m <= 32);
    bool largeWeight = (static_cast<uint64_t>(k) * static_cast<uint64_t>(n) >= 12ULL * 1024ULL * 1024ULL);
    bool veryNarrowN = (nTiles < aicCoreNum / 2u);
    if (!allowM || (!largeWeight && !veryNarrowN) || nTiles >= aicCoreNum * 2u || kBlks < 8u) {
        return 1u;
    }
    uint32_t maxS = std::min<uint32_t>(kBlks / 4u, 6u);
    if (maxS < 2u) {
        return 1u;
    }
    uint32_t bestS = 1u;
    uint64_t bestNum = nTiles;
    uint64_t bestDen = static_cast<uint64_t>((nTiles + aicCoreNum - 1) / aicCoreNum) * aicCoreNum;
    for (uint32_t s = 1u; s <= maxS; ++s) {
        uint64_t tasks = static_cast<uint64_t>(nTiles) * s;
        uint64_t waves = (tasks + aicCoreNum - 1) / aicCoreNum;
        uint64_t slots = waves * aicCoreNum;
        if (tasks * bestDen * 100ULL > bestNum * slots * 102ULL) {
            bestNum = tasks;
            bestDen = slots;
            bestS = s;
            if (tasks == slots) {
                break;
            }
        }
    }
    return bestS;
}

}  // namespace

static ge::graphStatus TilingSoftfp8W8a16Matmul(gert::TilingContext *context)
{
    if (!context || !context->GetPlatformInfo()) {
        return ge::GRAPH_FAILED;
    }
    const auto *xShapePtr = context->GetInputShape(0);
    const auto *wShapePtr = context->GetInputShape(1);
    const auto *sShapePtr = context->GetInputShape(2);
    const auto *xDesc = context->GetInputDesc(0);
    const auto *wDesc = context->GetInputDesc(1);
    const auto *sDesc = context->GetInputDesc(2);
    if (!xShapePtr || !wShapePtr || !sShapePtr || !xDesc || !wDesc || !sDesc) {
        return ge::GRAPH_FAILED;
    }

    const auto &xShape = xShapePtr->GetStorageShape();
    const auto &wShape = wShapePtr->GetStorageShape();
    const auto &sShape = sShapePtr->GetStorageShape();
    if (xShape.GetDimNum() != 2 || wShape.GetDimNum() != 2 || sShape.GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    if (xDesc->GetDataType() != ge::DT_BF16 || wDesc->GetDataType() != ge::DT_UINT8 ||
        sDesc->GetDataType() != ge::DT_FLOAT) {
        return ge::GRAPH_FAILED;
    }

    const int64_t m64 = xShape.GetDim(0);
    const int64_t k64 = xShape.GetDim(1);
    const int64_t n64 = wShape.GetDim(1);
    constexpr uint64_t kMaxUint32 = std::numeric_limits<uint32_t>::max();
    if (m64 <= 0 || k64 <= 0 || n64 <= 0 || static_cast<uint64_t>(m64) > kMaxUint32 ||
        static_cast<uint64_t>(k64) > kMaxUint32 || static_cast<uint64_t>(n64) > kMaxUint32) {
        return ge::GRAPH_FAILED;
    }
    if (wShape.GetDim(0) != k64) {
        return ge::GRAPH_FAILED;
    }
    const int64_t scaleRows = (k64 + kBlockSize - 1) / kBlockSize;
    const int64_t scaleCols = (n64 + kBlockSize - 1) / kBlockSize;
    if (sShape.GetDim(0) != scaleRows || sShape.GetDim(1) != scaleCols) {
        return ge::GRAPH_FAILED;
    }

    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    const uint32_t aicCoreNum = platform.GetCoreNumAic();
    if (aicCoreNum == 0) {
        return ge::GRAPH_FAILED;
    }

    uint32_t dispatchMode = SOFTFP8_MM_STANDARD_128X256;
    uint32_t splitK = 1u;
    uint64_t userWorkspaceSize = 0;

    const uint64_t mU64 = static_cast<uint64_t>(m64);
    const uint64_t nU64 = static_cast<uint64_t>(n64);
    const uint64_t kU64 = static_cast<uint64_t>(k64);
    const uint64_t coresU64 = static_cast<uint64_t>(aicCoreNum);

    // Adaptive dispatch with exact L2-friendly workspace sizing:
    // - Small-M (m <= 128): Split-K across K along 128-row scale boundaries, or 2-stage Kx128 B-strip prefetch
    //   when wide-N saturates cores, or standard K-tile ping-pong.
    // - Prefill K <= 8192 (m >= 256): L2-resident B-strip reuse (<= 96 MB) sized to avoid L2 spill.
    // - Prefill M > 256, 8192 < K <= 32768 (e.g., down_proj K=18944): K-chunked 1-stage 128x256 B-strip reuse
    //   with FP32 partial accumulation.
    // - Other shapes: dual-tile standard K-tile ping-pong.
    if (m64 <= 128) {
        if (n64 <= 3072) {
            splitK = SelectFP8SplitK(m64, n64, k64, 128, aicCoreNum);
            if (splitK > 1u) {
                dispatchMode = SOFTFP8_MM_SPLITK_128X128;
                uint64_t bWork = AlignUp512(2ULL * 256ULL * 128ULL * 2ULL * coresU64);
                userWorkspaceSize = bWork + static_cast<uint64_t>(splitK) * mU64 * nU64 * 4ULL;
            } else {
                dispatchMode = SOFTFP8_MM_STANDARD_256X128;
                userWorkspaceSize = 2ULL * 256ULL * 128ULL * 2ULL * coresU64;
            }
        } else {
            splitK = SelectFP8SplitK(m64, n64, k64, 256, aicCoreNum);
            uint64_t nTiles = (nU64 + 255ULL) / 256ULL;
            if (splitK > 1u) {
                dispatchMode = SOFTFP8_MM_SPLITK_128X256;
                uint64_t bWork = AlignUp512(2ULL * 256ULL * 256ULL * 2ULL * coresU64);
                userWorkspaceSize = bWork + static_cast<uint64_t>(splitK) * mU64 * nU64 * 4ULL;
            } else if (nTiles >= coresU64 * 4ULL && k64 <= 8192) {
                dispatchMode = SOFTFP8_MM_STRIP2_128X128;
                userWorkspaceSize = 2ULL * kU64 * 128ULL * 2ULL * coresU64;
            } else {
                dispatchMode = SOFTFP8_MM_STANDARD_128X256;
                userWorkspaceSize = 2ULL * 256ULL * 256ULL * 2ULL * coresU64;
            }
        }
    } else if (m64 > 256 && n64 < 4096 && k64 <= 8192) {
        dispatchMode = SOFTFP8_MM_STRIP2_256X128;
        userWorkspaceSize = 2ULL * kU64 * 128ULL * 2ULL * coresU64;
    } else if (m64 >= 2048 && n64 <= 4096 && k64 <= 8192) {
        dispatchMode = SOFTFP8_MM_STRIP2_256X128;
        userWorkspaceSize = 2ULL * kU64 * 128ULL * 2ULL * coresU64;
    } else if (m64 >= 256 && n64 >= 4096 && k64 <= 4096) {
        dispatchMode = SOFTFP8_MM_STRIP2_128X256;
        userWorkspaceSize = 2ULL * kU64 * 256ULL * 2ULL * coresU64;
    } else if (m64 == 256 && k64 <= 8192 && nU64 <= coresU64 * 256ULL) {
        dispatchMode = SOFTFP8_MM_STRIP1_128X256;
        userWorkspaceSize = 1ULL * kU64 * 256ULL * 2ULL * coresU64;
    } else if (m64 > 256 && k64 <= 8192) {
        dispatchMode = SOFTFP8_MM_STRIP2_256X128;
        userWorkspaceSize = 2ULL * kU64 * 128ULL * 2ULL * coresU64;
    } else if (m64 > 256 && k64 <= 32768) {
        dispatchMode = SOFTFP8_MM_STRIP1_SPLITK_128X256;
        splitK = static_cast<uint32_t>((kU64 + 6399ULL) / 6400ULL);
        if (splitK < 2u) {
            splitK = 2u;
        }
        uint64_t kBlks = (kU64 + static_cast<uint64_t>(kBlockSize) - 1ULL) / static_cast<uint64_t>(kBlockSize);
        uint64_t maxKSlice = ((kBlks + splitK - 1ULL) / splitK) * static_cast<uint64_t>(kBlockSize);
        if (maxKSlice > kU64) {
            maxKSlice = kU64;
        }
        uint64_t bWork = AlignUp512(1ULL * maxKSlice * 256ULL * 2ULL * coresU64);
        userWorkspaceSize = bWork + static_cast<uint64_t>(splitK) * mU64 * nU64 * 4ULL;
    } else if (m64 >= 192 || n64 <= 3072) {
        dispatchMode = SOFTFP8_MM_STANDARD_256X128;
        userWorkspaceSize = 2ULL * 256ULL * 128ULL * 2ULL * coresU64;
    } else {
        dispatchMode = SOFTFP8_MM_STANDARD_128X256;
        userWorkspaceSize = 2ULL * 256ULL * 256ULL * 2ULL * coresU64;
    }

    auto *raw = context->GetRawTilingData();
    auto *workspace = context->GetWorkspaceSizes(1);
    if (!raw || !raw->GetData() || raw->GetCapacity() < sizeof(SglSoftfp8W8a16MatmulTilingData) || !workspace) {
        return ge::GRAPH_FAILED;
    }
    auto *tiling = context->GetTilingData<SglSoftfp8W8a16MatmulTilingData>();
    if (!tiling) {
        return ge::GRAPH_FAILED;
    }

    tiling->m = static_cast<uint32_t>(m64);
    tiling->n = static_cast<uint32_t>(n64);
    tiling->k = static_cast<uint32_t>(k64);
    tiling->dispatchMode = dispatchMode;
    tiling->splitK = splitK;

    raw->SetDataSize(sizeof(SglSoftfp8W8a16MatmulTilingData));
    context->SetBlockDim(aicCoreNum);
    context->SetTilingKey(0);
    workspace[0] = static_cast<uint64_t>(platform.GetLibApiWorkSpaceSize()) + AlignUp512(userWorkspaceSize);
    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace ops {

static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    const auto *xShape = context->GetInputShape(0);
    const auto *wShape = context->GetInputShape(1);
    auto *yShape = context->GetOutputShape(0);
    if (!xShape || !wShape || !yShape) {
        return ge::GRAPH_FAILED;
    }
    if (xShape->GetDimNum() != 2 || wShape->GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    yShape->SetDimNum(2);
    yShape->SetDim(0, xShape->GetDim(0));
    yShape->SetDim(1, wShape->GetDim(1));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, ge::DT_BF16);
    return ge::GRAPH_SUCCESS;
}

class SglSoftfp8W8a16Matmul : public OpDef
{
public:
    explicit SglSoftfp8W8a16Matmul(const char *name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("weight")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("scale")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->SetInferShape(InferShape).SetInferDataType(InferDataType);
        this->AICore().SetTiling(optiling::TilingSoftfp8W8a16Matmul);
        for (const auto *config : SGL_CANN_CONFIGS) {
            this->AICore().AddConfig(config);
        }
    }
};

OP_ADD(SglSoftfp8W8a16Matmul);

}  // namespace ops
