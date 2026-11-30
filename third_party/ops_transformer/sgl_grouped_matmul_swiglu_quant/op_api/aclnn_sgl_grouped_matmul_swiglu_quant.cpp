/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "log/log.h"
#include <dlfcn.h>
#include <vector>
#include <new>
#include <string>
#include "aclnn_kernels/contiguous.h"
#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"
#include "opdev/shape_utils.h"
#include "opdev/tensor_view_utils.h"
#include "opdev/make_op_executor.h"
#include "sgl_grouped_matmul_swiglu_quant.h"
#include "aclnn_sgl_grouped_matmul_swiglu_quant_weight_nz.h"
#include "aclnn_sgl_grouped_matmul_swiglu_quant.h"
#include "../../grouped_matmul/op_api/grouped_matmul_util.h"
#include "../../grouped_matmul_swiglu_quant_v2/op_api/aclnn_grouped_matmul_swiglu_quant_weight_nz_v2.h"

using namespace op;

#ifdef __cplusplus
extern "C" {
#endif

static constexpr int64_t SPLIT = 2L;
static constexpr int64_t K_LIMIT_A8W8 = 65536L;
static constexpr int64_t K_LIMIT_A8W4 = 20000L;
static constexpr int64_t N_LIMIT = 10240L;
static constexpr int64_t NZ_DIM_4_INT8 = 32L;
static constexpr int64_t NZ_DIM_4_INT4 = 64L;
static constexpr int64_t NZ_DIM_3 = 16L;
static constexpr int64_t OUTPUT_IDX_0 = 0L;
static constexpr int64_t OUTPUT_IDX_1 = 1L;
static constexpr int64_t DIM_IDX_0 = 0L;
static constexpr int64_t DIM_IDX_1 = 1L;
static constexpr int64_t DIM_IDX_2 = 2L;
static constexpr int64_t DIM_IDX_3 = 4L;
static constexpr size_t X_DIM_LIMIT = 2UL;
static constexpr size_t WEIGHT_ND_DIM_LIMIT = 3UL;
static constexpr size_t WEIGHT_NZ_DIM_LIMIT = 5UL;
static constexpr size_t WEIGHT_SCALE_DIM_LIMIT = 2UL;
static constexpr size_t WEIGHT_SCALE_PERGROUP_DIM_LIMIT = 3UL;
static constexpr size_t WEIGHT_SCALE_PERCHANNEL_DIM_LIMIT = 2UL;
static constexpr size_t TOKEN_SCALE_DIM_LIMIT = 1UL;
static constexpr size_t BIAS_DIM_LIMIT = 2UL;
static constexpr size_t GROUP_LIST_DIM_LIMIT = 1UL;
static constexpr size_t QUANTOUT_DIM_LIMIT = 2UL;
static constexpr size_t QUANTSCALEOUT_DIM_LIMIT = 1UL;
static constexpr size_t INT4_PER_INT32 = 8UL;
bool isEnableWeightAssistanceMatrix = false;
int dequantMode = 0;

static const std::vector<DataType> X_DTYPE_SUPPORT_LIST = {DataType::DT_INT8};
static const std::vector<DataType> WEIGHT_DTYPE_SUPPORT_LIST = {DataType::DT_INT8, DataType::DT_INT4};
static const std::vector<DataType> WEIGHT_SCALE_DTYPE_SUPPORT_LIST = {DataType::DT_FLOAT, DataType::DT_FLOAT16,
                                                                      DataType::DT_BF16};
static const std::vector<DataType> WEIGHT_SCALE_A8W4_DTYPE_SUPPORT_LIST = {DataType::DT_UINT64};
static const std::vector<DataType> X_SCALE_DTYPE_SUPPORT_LIST = {DataType::DT_FLOAT, DataType::DT_FLOAT16,
                                                                 DataType::DT_BF16};
static const std::vector<DataType> GROUP_LIST_DTYPE_SUPPORT_LIST = {DataType::DT_INT64};
static const std::vector<DataType> QUANTOUT_DTYPE_SUPPORT_LIST = {DataType::DT_INT8};
static const std::vector<DataType> QUANTSCALEOUT_DTYPE_SUPPORT_LIST = {DataType::DT_FLOAT};
static const std::vector<DataType> BIAS_DTYPE_SUPPORT_LIST = {DataType::DT_FLOAT};

static std::string GetSwigluQuantScenarioName(const DataType& xDtype, const DataType& weightDtype)
{
    if (xDtype == DataType::DT_INT8 && weightDtype == DataType::DT_INT8) {
        return "A8W8";
    }
    if (xDtype == DataType::DT_INT8 && (weightDtype == DataType::DT_INT4 || weightDtype == DataType::DT_INT32)) {
        return "A8W4";
    }
    return "unsupported";
}

static bool CheckNotNull(const aclTensor* x, const aclTensor* weight, const aclTensor* bias, const aclTensor* offset,
                         const aclTensor* weightScale, const aclTensor* xScale, const aclTensor* groupList,
                         const aclTensor* output, const aclTensor* outputScale, const aclTensor* outputOffset,
                         const char* opName)
{
    OP_CHECK_NULL(x, return false);
    OP_CHECK_NULL(weight, return false);
    OP_CHECK_NULL(weightScale, return false);
    OP_CHECK_NULL(xScale, return false);
    OP_CHECK_NULL(groupList, return false);
    OP_CHECK_NULL(output, return false);
    OP_CHECK_NULL(outputScale, return false);
    if (x->GetDataType() == DataType::DT_INT8 && weight->GetDataType() == DataType::DT_INT8 && bias != nullptr) {
        OP_LOGW("In op [%s], when A8W8, nonzero bias is not supported. Features and accuracy are not guaranteed "
                "if inputting bias with values other than 0.",
                opName);
    } else if (x->GetDataType() == DataType::DT_INT8 && weight->GetDataType() == DataType::DT_INT4 && bias == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            "SglGroupedMatmulSwigluQuant", "bias",
            "In op [" + std::string(opName) + "], when A8W4, [" + std::string("bias") + "] must not be nullptr.");
        return false;
    }
    if (offset != nullptr) {
        OP_LOGW("In op [%s], when %s, nonzero offset is not supported. Features and accuracy are not guaranteed "
                "if inputting offset with values other than 0.",
                opName, GetSwigluQuantScenarioName(x->GetDataType(), weight->GetDataType()).c_str());
    }
    if (outputOffset != nullptr) {
        OP_LOGW("In op [%s], when %s, nonzero outputOffset is not supported. Features and accuracy are not "
                "guaranteed if inputting outputOffset with values other than 0.",
                opName, GetSwigluQuantScenarioName(x->GetDataType(), weight->GetDataType()).c_str());
    }
    return true;
}

static bool CheckInputOutDims_A8W8(const aclTensor* x, const aclTensor* weight, const aclTensor* weightScale,
                                   const aclTensor* xScale, const aclTensor* groupList, const aclTensor* output,
                                   const aclTensor* outputScale)
{
    OP_CHECK_WRONG_DIMENSION(x, X_DIM_LIMIT, return false);
    op::Format weightViewFormat = weight->GetViewFormat();
    if (IsPrivateFormat(weightViewFormat)) {
        OP_CHECK_WRONG_DIMENSION(weight, WEIGHT_NZ_DIM_LIMIT, return false);
    } else {
        OP_CHECK_WRONG_DIMENSION(weight, WEIGHT_ND_DIM_LIMIT, return false);
    }
    OP_CHECK_WRONG_DIMENSION(weightScale, WEIGHT_SCALE_DIM_LIMIT, return false);
    OP_CHECK_WRONG_DIMENSION(xScale, TOKEN_SCALE_DIM_LIMIT, return false);
    OP_CHECK_WRONG_DIMENSION(groupList, GROUP_LIST_DIM_LIMIT, return false);
    OP_CHECK_WRONG_DIMENSION(output, QUANTOUT_DIM_LIMIT, return false);
    OP_CHECK_WRONG_DIMENSION(outputScale, QUANTSCALEOUT_DIM_LIMIT, return false);
    return true;
}

static bool CheckInputOutDims_A8W4(const aclTensor* x, const aclTensor* weight, const aclTensor* bias,
                                   const aclTensor* weightScale, const aclTensor* xScale, const aclTensor* groupList,
                                   const aclTensor* output, const aclTensor* outputScale)
{
    OP_CHECK_WRONG_DIMENSION(x, X_DIM_LIMIT, return false);
    op::Format weightViewFormat = weight->GetViewFormat();
    if (IsPrivateFormat(weightViewFormat)) {
        OP_CHECK_WRONG_DIMENSION(weight, WEIGHT_NZ_DIM_LIMIT, return false);
    } else {
        OP_CHECK_WRONG_DIMENSION(weight, WEIGHT_ND_DIM_LIMIT, return false);
    }
    // 支持pergroup、perchannel量化weightScale分别为2维和3维
    OP_CHECK_MAX_DIM(weightScale, WEIGHT_SCALE_PERGROUP_DIM_LIMIT, return false);
    OP_CHECK_MIN_DIM(weightScale, WEIGHT_SCALE_PERCHANNEL_DIM_LIMIT, return false);
    OP_CHECK_WRONG_DIMENSION(bias, BIAS_DIM_LIMIT, return false);
    OP_CHECK_WRONG_DIMENSION(xScale, TOKEN_SCALE_DIM_LIMIT, return false);
    OP_CHECK_WRONG_DIMENSION(groupList, GROUP_LIST_DIM_LIMIT, return false);
    OP_CHECK_WRONG_DIMENSION(output, QUANTOUT_DIM_LIMIT, return false);
    OP_CHECK_WRONG_DIMENSION(outputScale, QUANTSCALEOUT_DIM_LIMIT, return false);
    return true;
}

static bool CheckInputOutShape_A8W8(const aclTensor* x, const aclTensor* weight, const aclTensor* weightScale,
                                    const aclTensor* xScale, const aclTensor* groupList, const aclTensor* output,
                                    const aclTensor* outputScale, const char* opName)
{
    int64_t m = x->GetViewShape().GetDim(0);
    int64_t k = x->GetViewShape().GetDim(1);
    int64_t n = weightScale->GetViewShape().GetDim(1);
    int64_t e = weight->GetViewShape().GetDim(0);
    if (n % SPLIT != 0) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON("SglGroupedMatmulSwigluQuant", "weight_scale",
                                                 "In op [" + std::string(opName) + "], when A8W8, the shape of [" +
                                                     std::string("weightScale") + "] is not supported, got [N " +
                                                     std::to_string(n) + "]. Constraint:[" +
                                                     std::string("N must be even when A8W8.") + "]");
        return false;
    }
    int64_t nAfterHalve = static_cast<int64_t>(n / SPLIT);
    // x的shape期望为[M, K]
    op::Shape xExpectShape = {m, k};
    // weight的NDshape期望为[E, K, N]
    op::Shape weightNDExpectShape = {e, k, n};
    // weight的NZshape期望为[E, N // 32, K // 16, 16, 32]
    op::Shape weightNZExpectShape = {e, static_cast<int64_t>(n / NZ_DIM_4_INT8), static_cast<int64_t>(k / NZ_DIM_3),
                                     NZ_DIM_3, NZ_DIM_4_INT8};
    // weightScale的shape期望为[E, N]
    op::Shape weightScaleExpectShape = {e, n};
    // xScale的shape期望为[E, N]
    op::Shape xScaleExpectShape = {m};
    // output的shape期望为[M, N]
    op::Shape outputExpectShape = {m, nAfterHalve};
    // outputScale的shape期望为[M]
    op::Shape outputScaleExpectShape = {m};
    op::Format weightViewFormat = weight->GetViewFormat();
    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(x, xExpectShape, return false);
    if (IsPrivateFormat(weightViewFormat)) {
        OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(weight, weightNZExpectShape, return false);
    } else {
        OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(weight, weightNDExpectShape, return false);
    }
    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(weightScale, weightScaleExpectShape, return false);
    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(xScale, xScaleExpectShape, return false);

    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(output, outputExpectShape, return false);
    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(outputScale, outputScaleExpectShape, return false);
    // groupList的长度应小于等于weight的专家数
    int64_t groupListLen = groupList->GetViewShape().GetDim(0);
    if (groupListLen > e) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            "SglGroupedMatmulSwigluQuant", "group_list",
            "In op [" + std::string(opName) + "], the shape of [" + std::string("groupList") +
                "] is not supported, got [length " + std::to_string(groupListLen) + "]. Constraint:[" +
                std::string("groupList") + " length should be in range of [1, " + std::to_string(e) + "] when A8W8]");
        return false;
    }
    if (n > N_LIMIT) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            "SglGroupedMatmulSwigluQuant", "weight_scale",
            "In op [" + std::string(opName) + "], the shape of [" + std::string("weightScale") +
                "] is not supported, got [N " + std::to_string(n) + "]. Constraint:[" +
                std::string("N must be less than or equal to 10240 when A8W8.") + "]");
        return false;
    }
    if (k >= K_LIMIT_A8W8) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            "SglGroupedMatmulSwigluQuant", "x",
            "In op [" + std::string(opName) + "], the shape of [" + std::string("x") +
                "] is not supported, got [tail axis dimension " + std::to_string(k) + "]. Constraint:[" +
                std::string("tail axis dimension must be lower than 65536 when A8W8.") + "]");
        return false;
    }
    return true;
}

static bool CheckInputOutShape_A8W4(const aclTensor* x, const aclTensor* weight, const aclTensor* bias,
                                    const aclTensor* weightScale, const aclTensor* xScale, const aclTensor* groupList,
                                    const aclTensor* output, const aclTensor* outputScale, const char* opName)
{
    int64_t e = weight->GetViewShape().GetDim(0);
    int64_t m = x->GetViewShape().GetDim(0);
    int64_t k = x->GetViewShape().GetDim(1);
    int64_t n = 1;
    int64_t KGroupCount = 1; // K轴的组数，perchannel场景相当于pergroup场景中的组数为1
    int64_t KGroupSize = k;  // K轴每组的元素个数
    op::Shape weightScaleExpectShape;
    // 通过weightScale的维度判断是否为perchannel 或 pergroup量化模式
    if (weightScale->GetViewShape().GetDimNum() == WEIGHT_SCALE_PERCHANNEL_DIM_LIMIT) {
        // weightScale入参在perchannel场景期望shape [E, N]
        n = weightScale->GetViewShape().GetDim(DIM_IDX_1);
        weightScaleExpectShape = {e, n};
    } else if (weightScale->GetViewShape().GetDimNum() == WEIGHT_SCALE_PERGROUP_DIM_LIMIT) {
        // weightScale入参在pergroup场景期望shape [E, KGroupCount, N]
        n = weightScale->GetViewShape().GetDim(DIM_IDX_2);
        KGroupCount = weightScale->GetViewShape().GetDim(DIM_IDX_1);
        KGroupSize = KGroupCount > 0 ? k / KGroupCount : k;
        weightScaleExpectShape = {e, KGroupCount, n};
    }
    if (KGroupCount == 0 || k % KGroupCount != 0) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            "SglGroupedMatmulSwigluQuant", "weight_scale, x",
            "In op [" + std::string(opName) + "], when A8W4, the number of groups along the k-axis is " +
                std::to_string(KGroupCount) + ", and the length of the k-axis is " + std::to_string(k) +
                ". The number of groups must be greater than 0, and k-axis length " + "%" +
                " number of groups == 0 must be true.");
        return false;
    }
    if (n % SPLIT != 0) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON("SglGroupedMatmulSwigluQuant", "weight_scale",
                                                 "In op [" + std::string(opName) + "], when A8W4, the shape of [" +
                                                     std::string("weightScale") + "] is not supported, got [N " +
                                                     std::to_string(n) + "]. Constraint:[" +
                                                     std::string("N must be even when A8W4.") + "]");
        return false;
    }
    int64_t nAfterHalve = static_cast<int64_t>(n / SPLIT);
    // x的shape期望为[M, K]
    op::Shape xExpectShape = {m, k};
    // weight的NDshape期望为[E, K, N]
    op::Shape weightNDExpectShape = {e, k, n};
    op::Shape biasExpectShape = {e, n};
    // weight的NZshape期望为[E, N // 64, K // 16, 16, 64]
    op::Shape weightNZExpectShape = {e, static_cast<int64_t>(n / NZ_DIM_4_INT4), static_cast<int64_t>(k / NZ_DIM_3),
                                     NZ_DIM_3, NZ_DIM_4_INT4};
    // xScale的shape期望为[E, N]
    op::Shape xScaleExpectShape = {m};
    // output的shape期望为[M, N]
    op::Shape outputExpectShape = {m, nAfterHalve};
    // outputScale的shape期望为[M]
    op::Shape outputScaleExpectShape = {m};
    op::Format weightViewFormat = weight->GetViewFormat();
    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(x, xExpectShape, return false);
    if (IsPrivateFormat(weightViewFormat)) {
        OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(weight, weightNZExpectShape, return false);
    } else {
        OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(weight, weightNDExpectShape, return false);
    }
    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(bias, biasExpectShape, return false);
    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(weightScale, weightScaleExpectShape, return false);
    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(xScale, xScaleExpectShape, return false);
    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(output, outputExpectShape, return false);
    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(outputScale, outputScaleExpectShape, return false);
    // groupList的长度应小于等于weight的专家数
    int64_t groupListLen = groupList->GetViewShape().GetDim(0);
    if (groupListLen > e) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            "SglGroupedMatmulSwigluQuant", "group_list",
            "In op [" + std::string(opName) + "], the shape of [" + std::string("groupList") +
                "] is not supported, got [length " + std::to_string(groupListLen) + "]. Constraint:[" +
                std::string("groupList") + " length should be in range of [1, " + std::to_string(e) + "] when A8W4]");
        return false;
    }
    if (n > N_LIMIT) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            "SglGroupedMatmulSwigluQuant", "weight_scale",
            "In op [" + std::string(opName) + "], the shape of [" + std::string("weightScale") +
                "] is not supported, got [N " + std::to_string(n) + "]. Constraint:[" +
                std::string("N must be less than or equal to 10240 when A8W4.") + "]");
        return false;
    }
    if (k >= K_LIMIT_A8W4) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            "SglGroupedMatmulSwigluQuant", "x",
            "In op [" + std::string(opName) + "], the shape of [" + std::string("x") +
                "] is not supported, got [tail axis dimension " + std::to_string(k) + "]. Constraint:[" +
                std::string("tail axis dimension must be lower than 20000 when A8W4.") + "]");
        return false;
    }
    (void)KGroupSize;
    return true;
}

static bool CheckDtypeValid(const aclTensor* x, const aclTensor* weight, const aclTensor* bias,
                            const aclTensor* weightScale, const aclTensor* xScale, const aclTensor* groupList,
                            const aclTensor* output, const aclTensor* outputScale)
{
    OP_CHECK_DTYPE_NOT_SUPPORT(x, X_DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(weight, WEIGHT_DTYPE_SUPPORT_LIST, return false);
    if (weight->GetDataType() == DataType::DT_INT4) {
        OP_CHECK_DTYPE_NOT_SUPPORT(bias, BIAS_DTYPE_SUPPORT_LIST, return false);
    }
    if (weight->GetDataType() == DataType::DT_INT4) {
        OP_CHECK_DTYPE_NOT_SUPPORT(weightScale, WEIGHT_SCALE_A8W4_DTYPE_SUPPORT_LIST, return false);
    } else if (weight->GetDataType() == DataType::DT_INT8) {
        OP_CHECK_DTYPE_NOT_SUPPORT(weightScale, WEIGHT_SCALE_DTYPE_SUPPORT_LIST, return false);
    }
    OP_CHECK_DTYPE_NOT_SUPPORT(xScale, X_SCALE_DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(groupList, GROUP_LIST_DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(output, QUANTOUT_DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(outputScale, QUANTSCALEOUT_DTYPE_SUPPORT_LIST, return false);

    return true;
}

static bool CheckFormat(const aclTensor* x, const aclTensor* weight, const aclTensor* output, const char* opName)
{
    bool isNZ = weight->GetStorageFormat() == op::Format::FORMAT_FRACTAL_NZ;
    std::string scenario = GetSwigluQuantScenarioName(x->GetDataType(), weight->GetDataType());
    if ((x->GetDataType() == DataType::DT_INT8 && weight->GetDataType() == DataType::DT_INT8) && !isNZ) {
        // fp16 in fp32 out that is split k template, not precision-advanced now
        OP_LOGE_FOR_INVALID_FORMAT_WITH_REASON(
            "SglGroupedMatmulSwigluQuant", "weight", op::ToString(weight->GetStorageFormat()).GetString(),
            "In op [" + std::string(opName) + "], when A8W8, the format of [" + std::string("weight") +
                "] is not supported, got [" + std::string(op::ToString(weight->GetStorageFormat()).GetString()) + "].");
        return false;
    }
    if (IsPrivateFormat(x->GetStorageFormat())) {
        OP_LOGE_FOR_INVALID_FORMAT_WITH_REASON(
            "SglGroupedMatmulSwigluQuant", "x",
            std::string(scenario.c_str()) + ", " + std::string(op::ToString(x->GetStorageFormat()).GetString()),
            "In op [" + std::string(opName) + "], when " + std::string(scenario.c_str()) + ", the format of [" +
                std::string("x") + "] is not supported, got [" +
                std::string(op::ToString(x->GetStorageFormat()).GetString()) + "].");
        return false;
    }
    if (IsPrivateFormat(output->GetStorageFormat())) {
        OP_LOGE_FOR_INVALID_FORMAT_WITH_REASON(
            "SglGroupedMatmulSwigluQuant", "output",
            std::string(scenario.c_str()) + ", " + std::string(op::ToString(output->GetStorageFormat()).GetString()),
            "In op [" + std::string(opName) + "], when " + std::string(scenario.c_str()) + ", the format of [" +
                std::string("output") + "] is not supported, got [" +
                std::string(op::ToString(output->GetStorageFormat()).GetString()) + "].");
        return false;
    }
    return true;
}

static void UnpackInt32ToInt4(const aclTensor*& tensorS32, const std::string& tensorType)
{
    OP_LOGD("Unpack %s from int32 to int4 start.", tensorType.c_str());
    auto tensorS4 = const_cast<aclTensor*>(tensorS32);
    op::Shape tensorShape = tensorS4->GetViewShape();
    auto viewShapeDim = tensorShape.GetDimNum();
    tensorShape[viewShapeDim - 1] = tensorShape[viewShapeDim - 1] * INT4_PER_INT32;
    tensorS4->SetViewShape(tensorShape);
    tensorS4->SetStorageShape(tensorShape);
    tensorS4->SetDataType(DataType::DT_INT4);
    OP_LOGD("Unpack %s from int32 to int4 finished.", tensorType.c_str());
}

static aclnnStatus CheckParams(const aclTensor* x, const aclTensor* weight, const aclTensor* bias,
                               const aclTensor* offset, const aclTensor* weightScale, const aclTensor* xScale,
                               const aclTensor* groupList, const aclTensor* output, const aclTensor* outputScale,
                               const aclTensor* outputOffset, const char* opName)
{
    // 1. 检查参数是否为空指针
    CHECK_RET(CheckNotNull(x, weight, bias, offset, weightScale, xScale, groupList, output, outputScale, outputOffset,
                           opName),
              ACLNN_ERR_PARAM_NULLPTR);
    // A8W8场景
    if (x->GetDataType() == DataType::DT_INT8 && weight->GetDataType() == DataType::DT_INT8) {
        // 2. 校验输入、输出参数维度
        CHECK_RET(CheckInputOutDims_A8W8(x, weight, weightScale, xScale, groupList, output, outputScale),
                  ACLNN_ERR_PARAM_INVALID);

        // 3. 校验输入、输出shape参数
        CHECK_RET(CheckInputOutShape_A8W8(x, weight, weightScale, xScale, groupList, output, outputScale, opName),
                  ACLNN_ERR_PARAM_INVALID);
    }
    // A8W4场景 INT32为兼容torch_npu考虑，实际计算时，1个INT32数据会被视为8个INT4数据
    if ((x->GetDataType() == DataType::DT_INT8 && weight->GetDataType() == DataType::DT_INT4) ||
        (x->GetDataType() == DataType::DT_INT8 && weight->GetDataType() == DataType::DT_INT32)) {
        // 将INT32视为8个Int4数据，调整viewShape和dtype便于后续统一校验
        if (weight->GetDataType() == DataType::DT_INT32) {
            UnpackInt32ToInt4(weight, "weight");
        }
        if (weightScale->GetDataType() == DataType::DT_INT64) {
            auto weightScale_fix = const_cast<aclTensor*>(weightScale);
            weightScale_fix->SetDataType(DataType::DT_UINT64);
        }
        // 2. 校验输入、输出参数维度
        CHECK_RET(CheckInputOutDims_A8W4(x, weight, bias, weightScale, xScale, groupList, output, outputScale),
                  ACLNN_ERR_PARAM_INVALID);

        // 3. 校验输入、输出shape参数
        CHECK_RET(CheckInputOutShape_A8W4(x, weight, bias, weightScale, xScale, groupList, output, outputScale, opName),
                  ACLNN_ERR_PARAM_INVALID);
    }
    // 4. 检查输入的数据类型是否在支持的数据类型范围之内
    CHECK_RET(CheckDtypeValid(x, weight, bias, weightScale, xScale, groupList, output, outputScale),
              ACLNN_ERR_PARAM_INVALID);

    // 5. 检查数据形状是否支持
    CHECK_RET(CheckFormat(x, weight, output, opName), ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

static aclnnStatus aclnnSglGroupedMatmulSwigluQuantGetWorkspaceSizeCommon(
    const aclTensor* x, const aclTensor* weight, const aclTensor* bias, const aclTensor* offset,
    const aclTensor* weightScale, const aclTensor* xScale, const aclTensor* groupList, double limited, aclTensor* output,
    aclTensor* outputScale, aclTensor* outputOffset, uint64_t* workspaceSize, aclOpExecutor** executor,
    const char* opName)
{
    // 固定写法，创建OpExecutor
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    // 固定写法，参数检查

    auto ret =
        CheckParams(x, weight, bias, offset, weightScale, xScale, groupList, output, outputScale, outputOffset, opName);

    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    // 空Tensor场景
    if (output->IsEmpty() || groupList->IsEmpty() || outputScale->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }
    // 转连续
    x = l0op::Contiguous(x, uniqueExecutor.get());
    CHECK_RET(x != nullptr, ACLNN_ERR_INNER_NULLPTR);
    // 若weight为私有格式，则不应该做连续性转换 （l0op::Contiguous接口会把viewShape赋值给storageShape）
    if (IsPrivateFormat(weight->GetStorageFormat())) {
        weight->SetOriginalShape(weight->GetViewShape());
    } else {
        weight = l0op::Contiguous(weight, uniqueExecutor.get());
    }
    CHECK_RET(weight != nullptr, ACLNN_ERR_INNER_NULLPTR);
    weightScale = l0op::Contiguous(weightScale, uniqueExecutor.get());
    CHECK_RET(weightScale != nullptr, ACLNN_ERR_INNER_NULLPTR);
    xScale = l0op::Contiguous(xScale, uniqueExecutor.get());
    CHECK_RET(xScale != nullptr, ACLNN_ERR_INNER_NULLPTR);
    groupList = l0op::Contiguous(groupList, uniqueExecutor.get());
    CHECK_RET(groupList != nullptr, ACLNN_ERR_INNER_NULLPTR);
    // 调用L0算子能力
    if (bias != nullptr) {
        isEnableWeightAssistanceMatrix = true;
        bias = l0op::Contiguous(bias, uniqueExecutor.get());
        CHECK_RET(bias != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }
    if (isEnableWeightAssistanceMatrix && weightScale->GetViewShape().GetDimNum() == WEIGHT_SCALE_PERGROUP_DIM_LIMIT) {
        dequantMode = 1;
    }
    auto ret_0 = l0op::SglGroupedMatmulSwigluQuant(x, weight, weightScale, xScale, groupList, static_cast<float>(limited), bias,
                                                isEnableWeightAssistanceMatrix, dequantMode, uniqueExecutor.get());
    CHECK_RET(ret_0 != std::tuple(nullptr, nullptr), ACLNN_ERR_INNER_NULLPTR);
    auto out0 = std::get<OUTPUT_IDX_0>(ret_0);
    auto ret_1 = l0op::ViewCopy(out0, output, uniqueExecutor.get());
    CHECK_RET(ret_1 != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto out1 = std::get<OUTPUT_IDX_1>(ret_0);
    auto ret_2 = l0op::ViewCopy(out1, outputScale, uniqueExecutor.get());
    CHECK_RET(ret_2 != nullptr, ACLNN_ERR_INNER_NULLPTR);
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

static bool ShouldRouteToSwigluQuantV2(const aclTensor* x, const aclTensor* weight)
{
    return x != nullptr && weight != nullptr && GetCurrentPlatformInfo().GetCurNpuArch() == NpuArch::DAV_3510 &&
           x->GetDataType() == DataType::DT_INT8 && weight->GetDataType() == DataType::DT_INT8;
}

aclnnStatus aclnnSglGroupedMatmulSwigluQuantGetWorkspaceSize(const aclTensor* x, const aclTensor* weight,
                                                          const aclTensor* bias, const aclTensor* offset,
                                                          const aclTensor* weightScale, const aclTensor* xScale,
                                                          const aclTensor* groupList, double limited, aclTensor* output,
                                                          aclTensor* outputScale, aclTensor* outputOffset,
                                                          uint64_t* workspaceSize, aclOpExecutor** executor)
{
    const char* opName = "sgl_grouped_matmul_swiglu_quant";
    OP_CHECK_COMM_INPUT(workspaceSize, executor);
    L2_DFX_PHASE_1(aclnnSglGroupedMatmulSwigluQuant, DFX_IN(x, weight, bias, offset, weightScale, xScale, groupList, limited),
                   DFX_OUT(output, outputScale, outputOffset));
    // 固定写法，创建OpExecutor
    return aclnnSglGroupedMatmulSwigluQuantGetWorkspaceSizeCommon(x, weight, bias, offset, weightScale, xScale, groupList, limited,
                                                               output, outputScale, outputOffset, workspaceSize,
                                                               executor, opName);
}

static aclnnStatus RouteToSwigluQuantWeightNzV2GetWorkspaceSize(const aclTensor* x, const aclTensor* weight,
                                                                const aclTensor* bias, const aclTensor* offset,
                                                                const aclTensor* weightScale, const aclTensor* xScale,
                                                                const aclTensor* groupList, aclTensor* output,
                                                                aclTensor* outputScale, aclTensor* outputOffset,
                                                                uint64_t* workspaceSize, aclOpExecutor** executor)
{
    // V2 has no offset input, so validate it here and delegate all other parameter checks to V2.
    OP_CHECK(offset == nullptr,
             OP_LOGE_FOR_INVALID_VALUE_WITH_REASON("aclnnSglGroupedMatmulSwigluQuantWeightNZGetWorkspaceSize", "offset",
                                                   "nonnull", "offset must be nullptr"),
             return ACLNN_ERR_PARAM_INVALID);
    // Reject null elements before constructing TensorLists.
    CHECK_RET(weightScale != nullptr, ACLNN_ERR_PARAM_NULLPTR);
    const aclTensor* weights[] = {weight};
    const aclTensor* scales[] = {weightScale};
    // Executor-owned list wrappers must not take ownership of the caller's tensors.
    auto listExecutor = CREATE_EXECUTOR();
    CHECK_RET(listExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    auto weightList = listExecutor->AllocTensorList(weights, 1);
    CHECK_RET(weightList != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto scaleList = listExecutor->AllocTensorList(scales, 1);
    CHECK_RET(scaleList != nullptr, ACLNN_ERR_INNER_NULLPTR);
    // Preserve the legacy pertoken/perchannel semantics and delegate validation to V2.
    return aclnnGroupedMatmulSwigluQuantWeightNzV2GetWorkspaceSize(x, weightList, scaleList, nullptr, bias, xScale,
                                                                   nullptr, groupList, 0, 0, 0, 0, nullptr, output,
                                                                   outputScale, workspaceSize, executor);
}

aclnnStatus aclnnSglGroupedMatmulSwigluQuantWeightNZGetWorkspaceSize(const aclTensor* x, const aclTensor* weight,
                                                                  const aclTensor* bias, const aclTensor* offset,
                                                                  const aclTensor* weightScale, const aclTensor* xScale,
                                                                  const aclTensor* groupList, double limited, aclTensor* output,
                                                                  aclTensor* outputScale, aclTensor* outputOffset,
                                                                  uint64_t* workspaceSize, aclOpExecutor** executor)
{
    const char* opName = "sgl_grouped_matmul_swiglu_quant";
    OP_CHECK_COMM_INPUT(workspaceSize, executor);
    L2_DFX_PHASE_1(aclnnSglGroupedMatmulSwigluQuantWeightNZ,
                   DFX_IN(x, weight, bias, offset, weightScale, xScale, groupList, limited),
                   DFX_OUT(output, outputScale, outputOffset));
    // Route before the legacy NZ format mutation and parameter checks.
    if (ShouldRouteToSwigluQuantV2(x, weight)) {
        OP_LOGI("Ascend 950 A8W8 routes aclnnSglGroupedMatmulSwigluQuantWeightNZGetWorkspaceSize to "
                "aclnnGroupedMatmulSwigluQuantWeightNzV2GetWorkspaceSize.");
        return RouteToSwigluQuantWeightNzV2GetWorkspaceSize(x, weight, bias, offset, weightScale, xScale, groupList,
                                                            output, outputScale, outputOffset, workspaceSize, executor);
    }
    // weight在该场景下强制绑定StorageFormat 和 ViewFormat 为NZ
    CHECK_RET(weight != nullptr, ACLNN_ERR_PARAM_NULLPTR);
    auto storgeShape = weight->GetStorageShape();
    auto viewShape = weight->GetViewShape();
    aclTensor* weightNZ = const_cast<aclTensor*>(weight);
    CHECK_COND((storgeShape.GetDimNum() == WEIGHT_NZ_DIM_LIMIT), ACLNN_ERR_PARAM_INVALID,
               "In op [%s], the shape of [%s] is not supported, got [%s with dim num %zu]. Constraint:[storage "
               "shape dim num must be 5 when A8W4 weight NZ swiglu quant].",
               opName, "weight", op::ToString(storgeShape).GetString(), storgeShape.GetDimNum());
    // weight的StorageFormat无条件视为NZ
    weightNZ->SetStorageFormat(op::Format::FORMAT_FRACTAL_NZ);
    if (viewShape.GetDimNum() == WEIGHT_NZ_DIM_LIMIT) {
        // 若weight的viewShape为5维则视为NZ
        weightNZ->SetViewFormat(op::Format::FORMAT_FRACTAL_NZ);
    } else if (viewShape.GetDimNum() == WEIGHT_ND_DIM_LIMIT) {
        // 若weight的viewShape为3维则视为ND
        weightNZ->SetViewFormat(op::Format::FORMAT_ND);
    }
    // 调用公共接口
    return aclnnSglGroupedMatmulSwigluQuantGetWorkspaceSizeCommon(x, weight, bias, offset, weightScale, xScale, groupList, limited,
                                                               output, outputScale, outputOffset, workspaceSize,
                                                               executor, opName);
}

aclnnStatus aclnnSglGroupedMatmulSwigluQuant(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                          aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnSglGroupedMatmulSwigluQuant);
    CHECK_COND(CommonOpExecutorRun(workspace, workspaceSize, executor, stream) == ACLNN_SUCCESS, ACLNN_ERR_INNER,
               "This is an error in SglGroupedMatmulSwigluQuant launch aicore");
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnSglGroupedMatmulSwigluQuantWeightNZ(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                                  aclrtStream stream)
{
    // Keep the public legacy API pair while forwarding execution on Ascend 950.
    if (GetCurrentPlatformInfo().GetCurNpuArch() == NpuArch::DAV_3510) {
        return aclnnGroupedMatmulSwigluQuantWeightNzV2(workspace, workspaceSize, executor, stream);
    }
    L2_DFX_PHASE_2(aclnnSglGroupedMatmulSwigluQuantWeightNZ);
    CHECK_COND(CommonOpExecutorRun(workspace, workspaceSize, executor, stream) == ACLNN_SUCCESS, ACLNN_ERR_INNER,
               "This is an error in SglGroupedMatmulSwigluQuantWeightNZ launch aicore");
    return ACLNN_SUCCESS;
}

#ifdef __cplusplus
}
#endif
