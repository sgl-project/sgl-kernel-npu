// Licensed under the BSD 3-Clause License (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "../op_kernel/softfp8_w8a16_grouped_matmul_tiling.h"
#include "register/op_def_registry.h"
#include "sgl_operator_config.h"
#include "tiling/platform/platform_ascendc.h"

#include <cstdint>
#include <limits>

namespace optiling {
namespace {

constexpr int64_t kBlockSize = 128;

uint64_t AlignUp512(uint64_t bytes)
{
    return (bytes + 511ULL) & ~511ULL;
}

}  // namespace

static ge::graphStatus TilingSoftfp8W8a16GroupedMatmul(gert::TilingContext *context)
{
    if (!context || !context->GetPlatformInfo()) {
        return ge::GRAPH_FAILED;
    }
    const auto *xShapePtr = context->GetInputShape(0);
    const auto *wShapePtr = context->GetInputShape(1);
    const auto *sShapePtr = context->GetInputShape(2);
    const auto *glShapePtr = context->GetInputShape(3);
    const auto *xDesc = context->GetInputDesc(0);
    const auto *wDesc = context->GetInputDesc(1);
    const auto *sDesc = context->GetInputDesc(2);
    const auto *glDesc = context->GetInputDesc(3);
    if (!xShapePtr || !wShapePtr || !sShapePtr || !glShapePtr || !xDesc || !wDesc || !sDesc || !glDesc) {
        return ge::GRAPH_FAILED;
    }

    const auto &xShape = xShapePtr->GetStorageShape();
    const auto &wShape = wShapePtr->GetStorageShape();
    const auto &sShape = sShapePtr->GetStorageShape();
    const auto &glShape = glShapePtr->GetStorageShape();
    if (xShape.GetDimNum() != 2 || wShape.GetDimNum() != 3 || sShape.GetDimNum() != 3 || glShape.GetDimNum() != 1) {
        return ge::GRAPH_FAILED;
    }
    if (xDesc->GetDataType() != ge::DT_BF16 || wDesc->GetDataType() != ge::DT_UINT8 ||
        sDesc->GetDataType() != ge::DT_FLOAT || glDesc->GetDataType() != ge::DT_INT64) {
        return ge::GRAPH_FAILED;
    }

    const int64_t m64 = xShape.GetDim(0);
    const int64_t k64 = xShape.GetDim(1);
    const int64_t g64 = wShape.GetDim(0);
    const int64_t n64 = wShape.GetDim(2);
    constexpr uint64_t kMaxUint32 = std::numeric_limits<uint32_t>::max();
    if (m64 <= 0 || k64 <= 0 || n64 <= 0 || g64 <= 0 || static_cast<uint64_t>(m64) > kMaxUint32 ||
        static_cast<uint64_t>(k64) > kMaxUint32 || static_cast<uint64_t>(n64) > kMaxUint32 ||
        static_cast<uint64_t>(g64) > kMaxUint32) {
        return ge::GRAPH_FAILED;
    }
    if (wShape.GetDim(1) != k64 || glShape.GetDim(0) != g64) {
        return ge::GRAPH_FAILED;
    }
    const int64_t scaleRows = (k64 + kBlockSize - 1) / kBlockSize;
    const int64_t scaleCols = (n64 + kBlockSize - 1) / kBlockSize;
    if (sShape.GetDim(0) != g64 || sShape.GetDim(1) != scaleRows || sShape.GetDim(2) != scaleCols) {
        return ge::GRAPH_FAILED;
    }

    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    const uint32_t aicCoreNum = platform.GetCoreNumAic();
    if (aicCoreNum == 0) {
        return ge::GRAPH_FAILED;
    }

    uint32_t dispatchMode = SOFTFP8_GMM_STANDARD_128X256;
    uint64_t userWorkspaceSize = 0;

    const uint64_t gU64 = static_cast<uint64_t>(g64);
    const uint64_t mU64 = static_cast<uint64_t>(m64);
    const uint64_t kU64 = static_cast<uint64_t>(k64);
    const uint64_t coresU64 = static_cast<uint64_t>(aicCoreNum);

    // Adaptive dispatch (capped at <= 96 MB strip workspace to prevent L2 spill):
    // - K <= 4096, g <= 16 && m <= g * 16: 2-stage 128x128x256 (higher core parallelism for small-G decode).
    // - K <= 4096, other: 2-stage 128x256x256 (wider HBM row bursts & fewer strips for large-G / prefill).
    // - 4096 < K <= 8192, m <= g * 64: 2-stage 128x128x256 (double-buffered async prefetch).
    // - 4096 < K <= 8192, m > g * 64: 1-stage 128x256x256 (<= 96 MB, halves A re-reads for heavy experts).
    // - K > 8192: 128x256x256 standard K-tile ping-pong.
    if (k64 <= 4096) {
        if (g64 <= 16 && mU64 <= gU64 * 16ULL) {
            dispatchMode = SOFTFP8_GMM_STRIP2_128X128;
            userWorkspaceSize = 2ULL * kU64 * 128ULL * 2ULL * coresU64;
        } else {
            dispatchMode = SOFTFP8_GMM_STRIP2_128X256;
            userWorkspaceSize = 2ULL * kU64 * 256ULL * 2ULL * coresU64;
        }
    } else if (k64 <= 8192) {
        if (mU64 <= gU64 * 64ULL) {
            dispatchMode = SOFTFP8_GMM_STRIP2_128X128;
            userWorkspaceSize = 2ULL * kU64 * 128ULL * 2ULL * coresU64;
        } else {
            dispatchMode = SOFTFP8_GMM_STRIP1_128X256;
            userWorkspaceSize = 1ULL * kU64 * 256ULL * 2ULL * coresU64;
        }
    } else {
        dispatchMode = SOFTFP8_GMM_STANDARD_128X256;
        userWorkspaceSize = 2ULL * 256ULL * 256ULL * 2ULL * coresU64;
    }

    auto *raw = context->GetRawTilingData();
    auto *workspace = context->GetWorkspaceSizes(1);
    if (!raw || !raw->GetData() || raw->GetCapacity() < sizeof(SglSoftfp8W8a16GroupedMatmulTilingData) || !workspace) {
        return ge::GRAPH_FAILED;
    }
    auto *tiling = context->GetTilingData<SglSoftfp8W8a16GroupedMatmulTilingData>();
    if (!tiling) {
        return ge::GRAPH_FAILED;
    }

    tiling->g = static_cast<uint32_t>(g64);
    tiling->m = static_cast<uint32_t>(m64);
    tiling->n = static_cast<uint32_t>(n64);
    tiling->k = static_cast<uint32_t>(k64);
    tiling->dispatchMode = dispatchMode;

    raw->SetDataSize(sizeof(SglSoftfp8W8a16GroupedMatmulTilingData));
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
    if (xShape->GetDimNum() != 2 || wShape->GetDimNum() != 3) {
        return ge::GRAPH_FAILED;
    }
    yShape->SetDimNum(2);
    yShape->SetDim(0, xShape->GetDim(0));
    yShape->SetDim(1, wShape->GetDim(2));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, ge::DT_BF16);
    return ge::GRAPH_SUCCESS;
}

class SglSoftfp8W8a16GroupedMatmul : public OpDef
{
public:
    explicit SglSoftfp8W8a16GroupedMatmul(const char *name) : OpDef(name)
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
        this->Input("group_list")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->SetInferShape(InferShape).SetInferDataType(InferDataType);
        this->AICore().SetTiling(optiling::TilingSoftfp8W8a16GroupedMatmul);
        for (const auto *config : SGL_CANN_CONFIGS) {
            this->AICore().AddConfig(config);
        }
    }
};

OP_ADD(SglSoftfp8W8a16GroupedMatmul);

}  // namespace ops
