/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file mega_moe_def.cpp
 */

#if __has_include("version/asc_devkit_version.h")
#include "version/asc_devkit_version.h"
#if ASC_DEVKIT_MAJOR > 9 || (ASC_DEVKIT_MAJOR == 9 && ASC_DEVKIT_MINOR > 0)
#define ENABLE_FORMAT_NZ_C0_32
#endif
#else
#define ENABLE_FORMAT_NZ_C0_32
#endif

#include <vector>
#include "register/op_def_registry.h"

namespace ops {
static void DefineArch92WeightSignatures(OpAICoreConfig &config)
{
    struct WeightSignature {
        ge::DataType dtype;
        ge::Format weight1Format;
        ge::Format weight2Format;
    };
    const WeightSignature signatures[] = {
        {ge::DT_FLOAT8_E5M2, ge::FORMAT_ND, ge::FORMAT_ND},
        {ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND, ge::FORMAT_ND},
        {ge::DT_FLOAT8_E4M3FN, ge::FORMAT_FRACTAL_NZ, ge::FORMAT_FRACTAL_NZ},
        {ge::DT_FLOAT4_E2M1, ge::FORMAT_ND, ge::FORMAT_FRACTAL_NZ},
        {ge::DT_FLOAT4_E2M1, ge::FORMAT_FRACTAL_NZ, ge::FORMAT_FRACTAL_NZ},
    };
    std::vector<ge::DataType> moeDtypes;
    std::vector<ge::DataType> sharedDtypes;
    std::vector<ge::Format> moeWeight1Formats;
    std::vector<ge::Format> moeWeight2Formats;
    std::vector<ge::Format> sharedWeight1Formats;
    std::vector<ge::Format> sharedWeight2Formats;
    // W1/W2 按行配对；原生 FP4 使用普通 NZ，避免独立列表展开无效的 dtype/format 组合。
    for (const auto &moe : signatures) {
        for (const auto &shared : signatures) {
            moeDtypes.push_back(moe.dtype);
            sharedDtypes.push_back(shared.dtype);
            moeWeight1Formats.push_back(moe.weight1Format);
            moeWeight2Formats.push_back(moe.weight2Format);
            sharedWeight1Formats.push_back(shared.weight1Format);
            sharedWeight2Formats.push_back(shared.weight2Format);
        }
    }
    auto defineWeight = [&](const char *name, const std::vector<ge::DataType> &dtypes,
                            const std::vector<ge::Format> &formats) {
        config.Input(name).ParamType(DYNAMIC).DataType(dtypes).Format(formats).IgnoreContiguous();
    };
    defineWeight("weight1", moeDtypes, moeWeight1Formats);
    defineWeight("weight2", moeDtypes, moeWeight2Formats);
    defineWeight("shared_weight1", sharedDtypes, sharedWeight1Formats);
    defineWeight("shared_weight2", sharedDtypes, sharedWeight2Formats);
}

class SglMegaMoe : public OpDef
{
public:
    explicit SglMegaMoe(const char *name) : OpDef(name)
    {
        this->Input("context")
            .ParamType(REQUIRED)
            .DataTypeList({ge::DT_INT32})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("x")
            .ParamType(REQUIRED)
            .DataTypeList({ge::DT_BF16, ge::DT_FLOAT8_E5M2, ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT4_E2M1})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("topk_ids")
            .ParamType(REQUIRED)
            .DataTypeList({ge::DT_INT32})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("topk_weights")
            .ParamType(REQUIRED)
            .DataTypeList({ge::DT_BF16, ge::DT_FLOAT})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("weight1")
            .ParamType(DYNAMIC)
            .DataType({
                // MoE W8 configs x shared W8 configs
                ge::DT_FLOAT8_E5M2,
                ge::DT_FLOAT8_E5M2,
                ge::DT_FLOAT8_E5M2,
                ge::DT_FLOAT8_E4M3FN,
                ge::DT_FLOAT8_E4M3FN,
                ge::DT_FLOAT8_E4M3FN,
                ge::DT_FLOAT8_E4M3FN,
                ge::DT_FLOAT8_E4M3FN,
                ge::DT_FLOAT8_E4M3FN,
#ifdef ENABLE_FORMAT_NZ_C0_32
                // MoE W8 configs x shared W4 configs
                ge::DT_FLOAT8_E5M2,
                ge::DT_FLOAT8_E5M2,
                ge::DT_FLOAT8_E4M3FN,
                ge::DT_FLOAT8_E4M3FN,
                ge::DT_FLOAT8_E4M3FN,
                ge::DT_FLOAT8_E4M3FN,
                // MoE W4 configs x shared W8 configs
                ge::DT_FLOAT4_E2M1,
                ge::DT_FLOAT4_E2M1,
                ge::DT_FLOAT4_E2M1,
                ge::DT_FLOAT4_E2M1,
                ge::DT_FLOAT4_E2M1,
                ge::DT_FLOAT4_E2M1,
                // MoE W4 configs x shared W4 configs
                ge::DT_FLOAT4_E2M1,
                ge::DT_FLOAT4_E2M1,
                ge::DT_FLOAT4_E2M1,
                ge::DT_FLOAT4_E2M1,
#endif
                // A16W16 的 MoE/shared 权重均为 BF16，分别选择 ND 或 NZ，共四种组合。
                ge::DT_BF16,
                ge::DT_BF16,
                ge::DT_BF16,
                ge::DT_BF16,
            })
            .Format({
                // MoE W8 configs x shared W8 configs
                ge::FORMAT_ND,
                ge::FORMAT_ND,
                ge::FORMAT_ND,
                ge::FORMAT_ND,
                ge::FORMAT_ND,
                ge::FORMAT_ND,
                ge::FORMAT_FRACTAL_NZ,
                ge::FORMAT_FRACTAL_NZ,
                ge::FORMAT_FRACTAL_NZ,
#ifdef ENABLE_FORMAT_NZ_C0_32
                // MoE W8 configs x shared W4 configs
                ge::FORMAT_ND,
                ge::FORMAT_ND,
                ge::FORMAT_ND,
                ge::FORMAT_ND,
                ge::FORMAT_FRACTAL_NZ,
                ge::FORMAT_FRACTAL_NZ,
                // MoE W4 configs x shared W8 configs
                ge::FORMAT_FRACTAL_NZ,
                ge::FORMAT_FRACTAL_NZ,
                ge::FORMAT_FRACTAL_NZ,
                ge::FORMAT_FRACTAL_NZ_C0_32,
                ge::FORMAT_FRACTAL_NZ_C0_32,
                ge::FORMAT_FRACTAL_NZ_C0_32,
                // MoE W4 configs x shared W4 configs
                ge::FORMAT_FRACTAL_NZ,
                ge::FORMAT_FRACTAL_NZ,
                ge::FORMAT_FRACTAL_NZ_C0_32,
                ge::FORMAT_FRACTAL_NZ_C0_32,
#endif
                // A16W16 组合顺序为 MoE/shared：ND/ND、ND/NZ、NZ/ND、NZ/NZ。
                ge::FORMAT_ND,
                ge::FORMAT_ND,
                ge::FORMAT_FRACTAL_NZ,
                ge::FORMAT_FRACTAL_NZ,
            });
        this->Input("weight2")
            .ParamType(DYNAMIC)
            .DataType({
                // MoE W8 configs x shared W8 configs
                ge::DT_FLOAT8_E5M2,
                ge::DT_FLOAT8_E5M2,
                ge::DT_FLOAT8_E5M2,
                ge::DT_FLOAT8_E4M3FN,
                ge::DT_FLOAT8_E4M3FN,
                ge::DT_FLOAT8_E4M3FN,
                ge::DT_FLOAT8_E4M3FN,
                ge::DT_FLOAT8_E4M3FN,
                ge::DT_FLOAT8_E4M3FN,
#ifdef ENABLE_FORMAT_NZ_C0_32
                // MoE W8 configs x shared W4 configs
                ge::DT_FLOAT8_E5M2,
                ge::DT_FLOAT8_E5M2,
                ge::DT_FLOAT8_E4M3FN,
                ge::DT_FLOAT8_E4M3FN,
                ge::DT_FLOAT8_E4M3FN,
                ge::DT_FLOAT8_E4M3FN,
                // MoE W4 configs x shared W8 configs
                ge::DT_FLOAT4_E2M1,
                ge::DT_FLOAT4_E2M1,
                ge::DT_FLOAT4_E2M1,
                ge::DT_FLOAT4_E2M1,
                ge::DT_FLOAT4_E2M1,
                ge::DT_FLOAT4_E2M1,
                // MoE W4 configs x shared W4 configs
                ge::DT_FLOAT4_E2M1,
                ge::DT_FLOAT4_E2M1,
                ge::DT_FLOAT4_E2M1,
                ge::DT_FLOAT4_E2M1,
#endif
                // A16W16 的 MoE/shared 权重均为 BF16，分别选择 ND 或 NZ，共四种组合。
                ge::DT_BF16,
                ge::DT_BF16,
                ge::DT_BF16,
                ge::DT_BF16,
            })
            .Format({
                // MoE W8 configs x shared W8 configs
                ge::FORMAT_ND,
                ge::FORMAT_ND,
                ge::FORMAT_ND,
                ge::FORMAT_ND,
                ge::FORMAT_ND,
                ge::FORMAT_ND,
                ge::FORMAT_FRACTAL_NZ,
                ge::FORMAT_FRACTAL_NZ,
                ge::FORMAT_FRACTAL_NZ,
#ifdef ENABLE_FORMAT_NZ_C0_32
                // MoE W8 configs x shared W4 configs
                ge::FORMAT_ND,
                ge::FORMAT_ND,
                ge::FORMAT_ND,
                ge::FORMAT_ND,
                ge::FORMAT_FRACTAL_NZ,
                ge::FORMAT_FRACTAL_NZ,
                // MoE W4 configs x shared W8 configs
                ge::FORMAT_FRACTAL_NZ_C0_32,
                ge::FORMAT_FRACTAL_NZ_C0_32,
                ge::FORMAT_FRACTAL_NZ_C0_32,
                ge::FORMAT_FRACTAL_NZ_C0_32,
                ge::FORMAT_FRACTAL_NZ_C0_32,
                ge::FORMAT_FRACTAL_NZ_C0_32,
                // MoE W4 configs x shared W4 configs
                ge::FORMAT_FRACTAL_NZ_C0_32,
                ge::FORMAT_FRACTAL_NZ_C0_32,
                ge::FORMAT_FRACTAL_NZ_C0_32,
                ge::FORMAT_FRACTAL_NZ_C0_32,
#endif
                // A16W16 组合顺序为 MoE/shared：ND/ND、ND/NZ、NZ/ND、NZ/NZ。
                ge::FORMAT_ND,
                ge::FORMAT_ND,
                ge::FORMAT_FRACTAL_NZ,
                ge::FORMAT_FRACTAL_NZ,
            });
        this->Input("weight_scales1")
            .ParamType(DYNAMIC)
            .DataTypeList({ge::DT_FLOAT8_E8M0})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("weight_scales2")
            .ParamType(DYNAMIC)
            .DataTypeList({ge::DT_FLOAT8_E8M0})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("bias1")
            .ParamType(DYNAMIC)
            .DataTypeList({ge::DT_FLOAT})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("bias2")
            .ParamType(DYNAMIC)
            .DataTypeList({ge::DT_FLOAT})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("x_active_mask")
            .ParamType(OPTIONAL)
            .DataTypeList({ge::DT_INT8})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("scales")
            .ParamType(OPTIONAL)
            .DataTypeList({ge::DT_FLOAT8_E8M0})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("shared_weight1")
            .ParamType(DYNAMIC)
            .DataType({
                // MoE W8 configs x shared W8 configs
                ge::DT_FLOAT8_E5M2,
                ge::DT_FLOAT8_E4M3FN,
                ge::DT_FLOAT8_E4M3FN,
                ge::DT_FLOAT8_E5M2,
                ge::DT_FLOAT8_E4M3FN,
                ge::DT_FLOAT8_E4M3FN,
                ge::DT_FLOAT8_E5M2,
                ge::DT_FLOAT8_E4M3FN,
                ge::DT_FLOAT8_E4M3FN,
#ifdef ENABLE_FORMAT_NZ_C0_32
                // MoE W8 configs x shared W4 configs
                ge::DT_FLOAT4_E2M1,
                ge::DT_FLOAT4_E2M1,
                ge::DT_FLOAT4_E2M1,
                ge::DT_FLOAT4_E2M1,
                ge::DT_FLOAT4_E2M1,
                ge::DT_FLOAT4_E2M1,
                // MoE W4 configs x shared W8 configs
                ge::DT_FLOAT8_E5M2,
                ge::DT_FLOAT8_E4M3FN,
                ge::DT_FLOAT8_E4M3FN,
                ge::DT_FLOAT8_E5M2,
                ge::DT_FLOAT8_E4M3FN,
                ge::DT_FLOAT8_E4M3FN,
                // MoE W4 configs x shared W4 configs
                ge::DT_FLOAT4_E2M1,
                ge::DT_FLOAT4_E2M1,
                ge::DT_FLOAT4_E2M1,
                ge::DT_FLOAT4_E2M1,
#endif
                // A16W16 的 MoE/shared 权重均为 BF16，分别选择 ND 或 NZ，共四种组合。
                ge::DT_BF16,
                ge::DT_BF16,
                ge::DT_BF16,
                ge::DT_BF16,
            })
            .Format({
                // MoE W8 configs x shared W8 configs
                ge::FORMAT_ND,
                ge::FORMAT_ND,
                ge::FORMAT_FRACTAL_NZ,
                ge::FORMAT_ND,
                ge::FORMAT_ND,
                ge::FORMAT_FRACTAL_NZ,
                ge::FORMAT_ND,
                ge::FORMAT_ND,
                ge::FORMAT_FRACTAL_NZ,
#ifdef ENABLE_FORMAT_NZ_C0_32
                // MoE W8 configs x shared W4 configs
                ge::FORMAT_FRACTAL_NZ,
                ge::FORMAT_FRACTAL_NZ_C0_32,
                ge::FORMAT_FRACTAL_NZ,
                ge::FORMAT_FRACTAL_NZ_C0_32,
                ge::FORMAT_FRACTAL_NZ,
                ge::FORMAT_FRACTAL_NZ_C0_32,
                // MoE W4 configs x shared W8 configs
                ge::FORMAT_ND,
                ge::FORMAT_ND,
                ge::FORMAT_FRACTAL_NZ,
                ge::FORMAT_ND,
                ge::FORMAT_ND,
                ge::FORMAT_FRACTAL_NZ,
                // MoE W4 configs x shared W4 configs
                ge::FORMAT_FRACTAL_NZ,
                ge::FORMAT_FRACTAL_NZ_C0_32,
                ge::FORMAT_FRACTAL_NZ,
                ge::FORMAT_FRACTAL_NZ_C0_32,
#endif
                // A16W16 组合顺序为 MoE/shared：ND/ND、ND/NZ、NZ/ND、NZ/NZ。
                ge::FORMAT_ND,
                ge::FORMAT_FRACTAL_NZ,
                ge::FORMAT_ND,
                ge::FORMAT_FRACTAL_NZ,
            });
        this->Input("shared_weight2")
            .ParamType(DYNAMIC)
            .DataType({
                // MoE W8 configs x shared W8 configs
                ge::DT_FLOAT8_E5M2,
                ge::DT_FLOAT8_E4M3FN,
                ge::DT_FLOAT8_E4M3FN,
                ge::DT_FLOAT8_E5M2,
                ge::DT_FLOAT8_E4M3FN,
                ge::DT_FLOAT8_E4M3FN,
                ge::DT_FLOAT8_E5M2,
                ge::DT_FLOAT8_E4M3FN,
                ge::DT_FLOAT8_E4M3FN,
#ifdef ENABLE_FORMAT_NZ_C0_32
                // MoE W8 configs x shared W4 configs
                ge::DT_FLOAT4_E2M1,
                ge::DT_FLOAT4_E2M1,
                ge::DT_FLOAT4_E2M1,
                ge::DT_FLOAT4_E2M1,
                ge::DT_FLOAT4_E2M1,
                ge::DT_FLOAT4_E2M1,
                // MoE W4 configs x shared W8 configs
                ge::DT_FLOAT8_E5M2,
                ge::DT_FLOAT8_E4M3FN,
                ge::DT_FLOAT8_E4M3FN,
                ge::DT_FLOAT8_E5M2,
                ge::DT_FLOAT8_E4M3FN,
                ge::DT_FLOAT8_E4M3FN,
                // MoE W4 configs x shared W4 configs
                ge::DT_FLOAT4_E2M1,
                ge::DT_FLOAT4_E2M1,
                ge::DT_FLOAT4_E2M1,
                ge::DT_FLOAT4_E2M1,
#endif
                // A16W16 的 MoE/shared 权重均为 BF16，分别选择 ND 或 NZ，共四种组合。
                ge::DT_BF16,
                ge::DT_BF16,
                ge::DT_BF16,
                ge::DT_BF16,
            })
            .Format({
                // MoE W8 configs x shared W8 configs
                ge::FORMAT_ND,
                ge::FORMAT_ND,
                ge::FORMAT_FRACTAL_NZ,
                ge::FORMAT_ND,
                ge::FORMAT_ND,
                ge::FORMAT_FRACTAL_NZ,
                ge::FORMAT_ND,
                ge::FORMAT_ND,
                ge::FORMAT_FRACTAL_NZ,
#ifdef ENABLE_FORMAT_NZ_C0_32
                // MoE W8 configs x shared W4 configs
                ge::FORMAT_FRACTAL_NZ_C0_32,
                ge::FORMAT_FRACTAL_NZ_C0_32,
                ge::FORMAT_FRACTAL_NZ_C0_32,
                ge::FORMAT_FRACTAL_NZ_C0_32,
                ge::FORMAT_FRACTAL_NZ_C0_32,
                ge::FORMAT_FRACTAL_NZ_C0_32,
                // MoE W4 configs x shared W8 configs
                ge::FORMAT_ND,
                ge::FORMAT_ND,
                ge::FORMAT_FRACTAL_NZ,
                ge::FORMAT_ND,
                ge::FORMAT_ND,
                ge::FORMAT_FRACTAL_NZ,
                // MoE W4 configs x shared W4 configs
                ge::FORMAT_FRACTAL_NZ_C0_32,
                ge::FORMAT_FRACTAL_NZ_C0_32,
                ge::FORMAT_FRACTAL_NZ_C0_32,
                ge::FORMAT_FRACTAL_NZ_C0_32,
#endif
                // A16W16 组合顺序为 MoE/shared：ND/ND、ND/NZ、NZ/ND、NZ/NZ。
                ge::FORMAT_ND,
                ge::FORMAT_FRACTAL_NZ,
                ge::FORMAT_ND,
                ge::FORMAT_FRACTAL_NZ,
            });
        this->Input("shared_weight_scales1")
            .ParamType(DYNAMIC)
            .DataTypeList({ge::DT_FLOAT8_E8M0})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("shared_weight_scales2")
            .ParamType(DYNAMIC)
            .DataTypeList({ge::DT_FLOAT8_E8M0})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("shared_bias1")
            .ParamType(DYNAMIC)
            .DataTypeList({ge::DT_FLOAT})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("shared_bias2")
            .ParamType(DYNAMIC)
            .DataTypeList({ge::DT_FLOAT})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("mask_buffer")
            .ParamType(OPTIONAL)
            .DataTypeList({ge::DT_INT32})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();

        this->Output("y").ParamType(REQUIRED).DataTypeList({ge::DT_BF16}).FormatList({ge::FORMAT_ND});
        this->Output("expert_token_nums").ParamType(REQUIRED).DataTypeList({ge::DT_INT32}).FormatList({ge::FORMAT_ND});

        this->Attr("moe_expert_num").AttrType(REQUIRED).Int();
        this->Attr("ep_world_size").AttrType(REQUIRED).Int();
        this->Attr("ccl_buffer_size").AttrType(REQUIRED).Int();
        this->Attr("max_recv_token_num").AttrType(OPTIONAL).Int(0);
        this->Attr("dispatch_quant_mode").AttrType(OPTIONAL).Int(0);
        this->Attr("dispatch_quant_out_dtype").AttrType(OPTIONAL).Int(static_cast<int>(ge::DT_UNDEFINED));
        this->Attr("shared_expert_quant_out_dtype").AttrType(OPTIONAL).Int(static_cast<int>(ge::DT_UNDEFINED));
        this->Attr("combine_quant_mode").AttrType(OPTIONAL).Int(0);
        this->Attr("comm_alg").AttrType(OPTIONAL).String("");
        this->Attr("num_max_tokens_per_rank").AttrType(OPTIONAL).Int(0);
        this->Attr("activation").AttrType(OPTIONAL).String("swiglu");
        this->Attr("activation_params").AttrType(OPTIONAL).ListFloat({});
        this->Attr("activation_out_dtype").AttrType(OPTIONAL).Int(static_cast<int>(ge::DT_UNDEFINED));
        this->Attr("transpose_weight1").AttrType(OPTIONAL).Bool(false);
        this->Attr("transpose_weight2").AttrType(OPTIONAL).Bool(false);
        this->Attr("weight1_interleave").AttrType(OPTIONAL).Int(0);
        this->Attr("topo_type").AttrType(OPTIONAL).Int(0);
        this->Attr("rank_num_per_server").AttrType(OPTIONAL).Int(2);  // 最少2个rank
        this->Attr("topk_weights_type").AttrType(OPTIONAL).Int(0);
        this->Attr("combine_comm_mode").AttrType(OPTIONAL).Int(0);
        OpAICoreConfig aicore_config;
        aicore_config.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("aclnnSupport.value", "support_aclnn")
            .ExtendCfgInfo("prebuildPattern.value", "Opaque")
            .ExtendCfgInfo("jitCompile.flag", "static_true")
            .ExtendCfgInfo("multiKernelSupportDynamicGraph.value", "multi_kernel")
            .ExtendCfgInfo("opFile.value", "mega_moe_apt");

        this->AICore().AddConfig("ascend950", aicore_config);

        OpAICoreConfig aicore_config_arch92;
        aicore_config_arch92.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("aclnnSupport.value", "support_aclnn")
            .ExtendCfgInfo("prebuildPattern.value", "Opaque")
            .ExtendCfgInfo("jitCompile.flag", "static_true")
            .ExtendCfgInfo("multiKernelSupportDynamicGraph.value", "multi_kernel")
            .ExtendCfgInfo("opFile.value", "mega_moe_apt_arch92");
        DefineArch92WeightSignatures(aicore_config_arch92);
        this->AICore().AddConfig("ascend960dt", aicore_config_arch92);

        const std::vector<ge::DataType> ioTypes = {
            ge::DT_FLOAT16, ge::DT_BF16, ge::DT_BF16, ge::DT_FLOAT16, ge::DT_BF16, ge::DT_BF16,
            ge::DT_FLOAT16, ge::DT_BF16, ge::DT_BF16, ge::DT_FLOAT16, ge::DT_BF16, ge::DT_BF16,
            ge::DT_FLOAT16, ge::DT_BF16, ge::DT_BF16, ge::DT_FLOAT16, ge::DT_BF16, ge::DT_BF16};
        const std::vector<ge::DataType> weightTypes = {
            ge::DT_INT4,    ge::DT_INT4, ge::DT_INT4, ge::DT_INT32,   ge::DT_INT32, ge::DT_INT32,
            ge::DT_FLOAT16, ge::DT_BF16, ge::DT_BF16, ge::DT_FLOAT16, ge::DT_BF16,  ge::DT_BF16,
            ge::DT_INT8,    ge::DT_INT8, ge::DT_INT8, ge::DT_INT8,    ge::DT_INT8,  ge::DT_INT8};
        const std::vector<ge::Format> weightFormats = {
            ge::FORMAT_FRACTAL_NZ, ge::FORMAT_FRACTAL_NZ, ge::FORMAT_FRACTAL_NZ, ge::FORMAT_FRACTAL_NZ,
            ge::FORMAT_FRACTAL_NZ, ge::FORMAT_FRACTAL_NZ, ge::FORMAT_ND,         ge::FORMAT_ND,
            ge::FORMAT_ND,         ge::FORMAT_FRACTAL_NZ, ge::FORMAT_FRACTAL_NZ, ge::FORMAT_FRACTAL_NZ,
            ge::FORMAT_ND,         ge::FORMAT_ND,         ge::FORMAT_ND,         ge::FORMAT_FRACTAL_NZ,
            ge::FORMAT_FRACTAL_NZ, ge::FORMAT_FRACTAL_NZ};

        OpAICoreConfig aicore_config_arch22;
        aicore_config_arch22.Input("context")
            .ParamType(REQUIRED)
            .DataTypeList({ge::DT_INT32})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        aicore_config_arch22.Input("x")
            .ParamType(REQUIRED)
            .DataType(ioTypes)
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        aicore_config_arch22.Input("topk_ids")
            .ParamType(REQUIRED)
            .DataTypeList({ge::DT_INT32})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        aicore_config_arch22.Input("topk_weights").ParamType(REQUIRED).FormatList({ge::FORMAT_ND}).AutoContiguous();
        aicore_config_arch22.Input("weight1")
            .ParamType(DYNAMIC)
            .DataType(weightTypes)
            .Format(weightFormats)
            .IgnoreContiguous();
        aicore_config_arch22.Input("weight2")
            .ParamType(DYNAMIC)
            .DataType(weightTypes)
            .Format(weightFormats)
            .IgnoreContiguous();
        aicore_config_arch22.Input("weight_scales1")
            .ParamType(DYNAMIC)
            .DataTypeList({ge::DT_UINT64})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        aicore_config_arch22.Input("weight_scales2")
            .ParamType(DYNAMIC)
            .DataTypeList({ge::DT_UINT64})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        aicore_config_arch22.Input("bias1")
            .ParamType(DYNAMIC)
            .DataTypeList({ge::DT_FLOAT})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        aicore_config_arch22.Input("bias2")
            .ParamType(DYNAMIC)
            .DataTypeList({ge::DT_FLOAT})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        aicore_config_arch22.Input("x_active_mask")
            .ParamType(OPTIONAL)
            .DataTypeList({ge::DT_INT8})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        aicore_config_arch22.Input("scales")
            .ParamType(OPTIONAL)
            .DataTypeList({ge::DT_FLOAT})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        aicore_config_arch22.Input("shared_weight1")
            .ParamType(DYNAMIC)
            .DataType(weightTypes)
            .Format(weightFormats)
            .IgnoreContiguous();
        aicore_config_arch22.Input("shared_weight2")
            .ParamType(DYNAMIC)
            .DataType(weightTypes)
            .Format(weightFormats)
            .IgnoreContiguous();
        aicore_config_arch22.Input("shared_weight_scales1")
            .ParamType(DYNAMIC)
            .DataTypeList({ge::DT_UINT64})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        aicore_config_arch22.Input("shared_weight_scales2")
            .ParamType(DYNAMIC)
            .DataTypeList({ge::DT_UINT64})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        aicore_config_arch22.Input("shared_bias1")
            .ParamType(DYNAMIC)
            .DataTypeList({ge::DT_FLOAT})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        aicore_config_arch22.Input("shared_bias2")
            .ParamType(DYNAMIC)
            .DataTypeList({ge::DT_FLOAT})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        aicore_config_arch22.Input("mask_buffer")
            .ParamType(OPTIONAL)
            .DataTypeList({ge::DT_INT32})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();

        aicore_config_arch22.Output("y").ParamType(REQUIRED).DataType(ioTypes).FormatList({ge::FORMAT_ND});
        aicore_config_arch22.Output("expert_token_nums")
            .ParamType(REQUIRED)
            .DataTypeList({ge::DT_INT32})
            .FormatList({ge::FORMAT_ND});

        aicore_config_arch22.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("aclnnSupport.value", "support_aclnn")
            .ExtendCfgInfo("prebuildPattern.value", "Opaque")
            .ExtendCfgInfo("jitCompile.flag", "static_false")
            .ExtendCfgInfo("multiKernelSupportDynamicGraph.value", "multi_kernel");

        // A3 adds shared-expert signatures and allows either top-k weight dtype.
        OpAICoreConfig aicore_config_a3;
        aicore_config_a3 = aicore_config_arch22;
        aicore_config_arch22.Input("topk_weights")
            .DataType({ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT,
                       ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_BF16,
                       ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT});
        aicore_config_a3.Input("topk_weights").DataTypeList({ge::DT_BF16, ge::DT_FLOAT});

        // Each added signature uses BF16 x and y.
        auto a3IoTypes = ioTypes;
        a3IoTypes.insert(a3IoTypes.end(), 4, ge::DT_BF16);

        // Ordered signatures: mixed NZ/NZ, routed W8/shared W4, routed W4/shared W8, then mixed NZ/ND.
        auto a3RoutedTypes = weightTypes;
        a3RoutedTypes.insert(a3RoutedTypes.end(), {ge::DT_INT8, ge::DT_INT8, ge::DT_INT4, ge::DT_INT8});
        auto a3SharedW1Types = weightTypes;
        a3SharedW1Types.insert(a3SharedW1Types.end(), {ge::DT_INT8, ge::DT_INT4, ge::DT_INT8, ge::DT_INT8});
        auto a3SharedW2Types = weightTypes;
        a3SharedW2Types.insert(a3SharedW2Types.end(), {ge::DT_BF16, ge::DT_INT4, ge::DT_INT8, ge::DT_BF16});

        auto a3WeightFormats = weightFormats;
        a3WeightFormats.insert(a3WeightFormats.end(), 4, ge::FORMAT_FRACTAL_NZ);
        auto a3SharedW2Formats = a3WeightFormats;
        a3SharedW2Formats.back() = ge::FORMAT_ND;

        aicore_config_a3.Input("x").DataType(a3IoTypes);
        aicore_config_a3.Input("weight1").DataType(a3RoutedTypes).Format(a3WeightFormats);
        aicore_config_a3.Input("weight2").DataType(a3RoutedTypes).Format(a3WeightFormats);
        aicore_config_a3.Input("shared_weight1").DataType(a3SharedW1Types).Format(a3WeightFormats);
        aicore_config_a3.Input("shared_weight2").DataType(a3SharedW2Types).Format(a3SharedW2Formats);
        aicore_config_a3.Output("y").DataType(a3IoTypes);

        this->AICore().AddConfig("ascend910_93", aicore_config_a3);

        // A2 adds routed W4 / shared W8 signatures: shared experts run as a serial
        // independent stage after the routed experts, so the shared FFN may use a
        // different weight dtype and I from the routed FFN.
        OpAICoreConfig aicore_config_a2;
        aicore_config_a2 = aicore_config_arch22;
        // aicore_config_arch22 carries one topk_weights dtype per signature (18). The
        // copy inherits it, and opbuild requires it to match the signature count of the
        // SoC it is registered for; redeclare the full list with one entry per signature
        // below. Redeclaring it with DataTypeList does not replace the inherited list.
        aicore_config_a2.Input("topk_weights")
            .DataType({ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT,
                       ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_BF16,
                       ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT,
                       // routed W4 / shared W8 signatures added for A2
                       ge::DT_FLOAT, ge::DT_FLOAT});

        // Each added signature uses BF16 x and y.
        auto a2IoTypes = ioTypes;
        a2IoTypes.insert(a2IoTypes.end(), 2, ge::DT_BF16);

        // Ordered signatures: routed INT4 / shared INT8, routed INT32 (packed INT4) / shared INT8.
        auto a2RoutedTypes = weightTypes;
        a2RoutedTypes.insert(a2RoutedTypes.end(), {ge::DT_INT4, ge::DT_INT32});
        auto a2SharedTypes = weightTypes;
        a2SharedTypes.insert(a2SharedTypes.end(), {ge::DT_INT8, ge::DT_INT8});
        auto a2WeightFormats = weightFormats;
        a2WeightFormats.insert(a2WeightFormats.end(), 2, ge::FORMAT_FRACTAL_NZ);

        aicore_config_a2.Input("x").DataType(a2IoTypes);
        aicore_config_a2.Input("weight1").DataType(a2RoutedTypes).Format(a2WeightFormats);
        aicore_config_a2.Input("weight2").DataType(a2RoutedTypes).Format(a2WeightFormats);
        aicore_config_a2.Input("shared_weight1").DataType(a2SharedTypes).Format(a2WeightFormats);
        aicore_config_a2.Input("shared_weight2").DataType(a2SharedTypes).Format(a2WeightFormats);
        aicore_config_a2.Output("y").DataType(a2IoTypes);

        this->AICore().AddConfig("ascend910b", aicore_config_a2);
    }
};

OP_ADD(SglMegaMoe);

}  // namespace ops
