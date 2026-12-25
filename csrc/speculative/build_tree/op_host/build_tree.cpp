// Licensed under the BSD 3-Clause License  (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// Provenance: sgl-project/sglang sgl-kernel/csrc/speculative/eagle_utils.cu
// -> sgl-kernel-npu csrc/build_tree/ -> this independent CANN implementation.
// The original import revision is unknown. Computation is preserved; the native
// CANN interface and tiling transport are adapted here.

#include "../op_kernel/build_tree_tiling.h"
#include "register/op_def_registry.h"
#include "sgl_operator_config.h"
#include "tiling/platform/platform_ascendc.h"
#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <limits>

namespace optiling {

static ge::graphStatus TilingBuildTree(gert::TilingContext *context)
{
    const auto *parents = context->GetInputShape(0);
    const auto *selected = context->GetInputShape(1);
    const auto *verifiedSeqLen = context->GetInputShape(2);
    const auto *mask = context->GetInputShape(3);
    const auto *attrs = context->GetAttrs();
    if (!parents || !selected || !verifiedSeqLen || !mask || !attrs || !context->GetPlatformInfo()) {
        return ge::GRAPH_FAILED;
    }
    const auto *topk = attrs->GetAttrPointer<int64_t>(0);
    const auto *depth = attrs->GetAttrPointer<int64_t>(1);
    const auto *draftTokenNum = attrs->GetAttrPointer<int64_t>(2);
    const auto *mode = attrs->GetAttrPointer<int64_t>(3);
    if (!topk || !depth || !draftTokenNum || !mode) return ge::GRAPH_FAILED;
    if (*mode != sglang::npu_kernel::FULL_MASK && *mode != sglang::npu_kernel::QLEN_ONLY) return ge::GRAPH_FAILED;
    if (*topk <= 0 || *depth <= 0 || *draftTokenNum <= 0) return ge::GRAPH_FAILED;
    if (*depth > 1 && *topk > (std::numeric_limits<int64_t>::max() - 1) / (*depth - 1)) return ge::GRAPH_FAILED;
    for (size_t index = 0; index < 8; ++index) {
        const auto *desc = context->GetInputDesc(index);
        const auto *shape = context->GetInputShape(index);
        if (!desc || !shape || desc->GetDataType() != (index == 3 ? ge::DT_BOOL : ge::DT_INT64)) {
            return ge::GRAPH_FAILED;
        }
    }
    const auto &parentShape = parents->GetStorageShape();
    const auto &maskShape = mask->GetStorageShape();
    if (parentShape.GetDimNum() == 0 || maskShape.GetDimNum() == 0) return ge::GRAPH_FAILED;

    const int64_t batchSize64 = parentShape.GetDim(0);
    const int64_t maskSize = maskShape.GetShapeSize();
    if (batchSize64 <= 0 || batchSize64 > std::numeric_limits<int32_t>::max() || maskSize <= 0) {
        return ge::GRAPH_FAILED;
    }

    constexpr uint64_t kMaxI64 = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
    const uint64_t batchU = static_cast<uint64_t>(batchSize64);
    const uint64_t draftU = static_cast<uint64_t>(*draftTokenNum);
    const int64_t parentStride = (*topk) * (*depth - 1) + 1;
    if (*depth > 1) {
        if (static_cast<uint64_t>(parentStride) > kMaxI64 / batchU ||
            parentShape.GetShapeSize() < batchSize64 * parentStride) {
            return ge::GRAPH_FAILED;
        }
    }
    if (draftU > kMaxI64 / batchU) return ge::GRAPH_FAILED;
    const int64_t totalDraftTokens = batchSize64 * (*draftTokenNum);
    const int64_t totalSelected = batchSize64 * (*draftTokenNum - 1);
    if (selected->GetStorageShape().GetShapeSize() < totalSelected ||
        verifiedSeqLen->GetStorageShape().GetShapeSize() < batchSize64) {
        return ge::GRAPH_FAILED;
    }
    for (size_t index = 4; index < 8; ++index) {
        if (context->GetInputShape(index)->GetStorageShape().GetShapeSize() < totalDraftTokens) {
            return ge::GRAPH_FAILED;
        }
    }
    if (draftU > std::numeric_limits<uint64_t>::max() / draftU ||
        batchU > static_cast<uint64_t>(maskSize) / (draftU * draftU)) {
        return ge::GRAPH_FAILED;
    }

    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    uint64_t ubSize = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    constexpr uint64_t kAlign32B = 32;
    constexpr uint64_t kReservedUbBytes = 16384;
    if (ubSize <= kReservedUbBytes || draftU > (std::numeric_limits<uint64_t>::max() - kAlign32B) / sizeof(int64_t)) {
        return ge::GRAPH_FAILED;
    }
    const uint64_t usableUb = ubSize - kReservedUbBytes;
    const uint64_t maskBufBytes = ((draftU * sizeof(bool) + kAlign32B - 1) / kAlign32B) * kAlign32B;
    const uint64_t i64BufBytes = ((draftU * sizeof(int64_t) + kAlign32B - 1) / kAlign32B) * kAlign32B;
    if (i64BufBytes > std::numeric_limits<uint32_t>::max() || i64BufBytes > usableUb / 4 ||
        maskBufBytes > usableUb - 4 * i64BufBytes) {
        return ge::GRAPH_FAILED;
    }

    const int32_t batchSize = static_cast<int32_t>(batchSize64);
    const int32_t maxAivCore = static_cast<int32_t>(platform.GetCoreNumAiv());
    if (maxAivCore <= 0) return ge::GRAPH_FAILED;
    const int32_t blockDim = std::min(maxAivCore, batchSize);
    if (blockDim <= 0) return ge::GRAPH_FAILED;

    auto *raw = context->GetRawTilingData();
    auto *workspace = context->GetWorkspaceSizes(1);
    using TilingData = sglang::npu_kernel::BuildTreeTilingData;
    if (!raw || !raw->GetData() || raw->GetCapacity() < sizeof(TilingData) || !workspace) return ge::GRAPH_FAILED;
    auto *tiling = context->GetTilingData<TilingData>();
    if (!tiling) return ge::GRAPH_FAILED;
    tiling->topk = *topk;
    tiling->depth = *depth;
    tiling->draft_token_num = *draftTokenNum;
    tiling->tree_mask_mode = *mode;
    tiling->mask_size = maskSize;
    tiling->batch_size = batchSize;
    const int32_t numBigCore = batchSize % blockDim;
    tiling->big_core_num = numBigCore == 0 ? blockDim : numBigCore;
    tiling->big_core_tile_num =
        static_cast<int32_t>((static_cast<int64_t>(batchSize) + static_cast<int64_t>(blockDim) - 1) / blockDim);
    tiling->small_core_tile_num = batchSize / blockDim;
    raw->SetDataSize(sizeof(TilingData));
    context->SetBlockDim(static_cast<uint32_t>(blockDim));
    context->SetTilingKey(0);
    workspace[0] = platform.GetLibApiWorkSpaceSize();
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ops {
static ge::graphStatus InferShapeBuildTree(gert::InferShapeContext *context)
{
    for (size_t index = 0; index < 5; ++index) {
        const auto *input = context->GetInputShape(index + 3);
        auto *output = context->GetOutputShape(index);
        if (!input || !output) return ge::GRAPH_FAILED;
        *output = *input;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeBuildTree(gert::InferDataTypeContext *context)
{
    for (size_t index = 0; index < 5; ++index)
        context->SetOutputDataType(index, context->GetInputDataType(index + 3));
    return ge::GRAPH_SUCCESS;
}

class SglBuildTree : public OpDef
{
public:
    explicit SglBuildTree(const char *name) : OpDef(name)
    {
        for (const auto *input : {"parent_list", "selected_index", "verified_seq_len"}) {
            this->Input(input)
                .ParamType(REQUIRED)
                .DataType({ge::DT_INT64})
                .Format({ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND});
        }
        this->Input("tree_mask")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BOOL})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        for (const auto *input : {"positions", "retrive_index", "retrive_next_token", "retrive_next_sibling"}) {
            this->Input(input)
                .ParamType(REQUIRED)
                .DataType({ge::DT_INT64})
                .Format({ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND});
        }
        // Same-name required outputs generate the ACLNN in-place Ref arguments.
        this->Output("tree_mask")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BOOL})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        for (const auto *output : {"positions", "retrive_index", "retrive_next_token", "retrive_next_sibling"}) {
            this->Output(output)
                .ParamType(REQUIRED)
                .DataType({ge::DT_INT64})
                .Format({ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND});
        }
        for (const auto *attr : {"topk", "depth", "draft_token_num", "tree_mask_mode"})
            this->Attr(attr).AttrType(REQUIRED).Int();
        this->SetInferShape(InferShapeBuildTree).SetInferDataType(InferDataTypeBuildTree);
        this->AICore().SetTiling(optiling::TilingBuildTree);
        for (const auto *config : SGL_CANN_CONFIGS)
            this->AICore().AddConfig(config);
    }
};
OP_ADD(SglBuildTree);
}  // namespace ops
