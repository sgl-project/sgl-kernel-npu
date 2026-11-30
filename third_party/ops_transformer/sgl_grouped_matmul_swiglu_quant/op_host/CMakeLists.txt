# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

if (BUILD_OPEN_PROJECT)
    # Include V2 and its grouped_matmul tiling implementation for single-operator builds.
    set(sgl_grouped_matmul_swiglu_quant_depends gmm/grouped_matmul_swiglu_quant_v2 gmm/grouped_matmul
        CACHE INTERNAL "Dependencies for sgl_grouped_matmul_swiglu_quant")
    set(sgl_grouped_matmul_swiglu_quant_apt_depends gmm/grouped_matmul_swiglu_quant_v2 gmm/grouped_matmul
        CACHE INTERNAL "Dependencies for sgl_grouped_matmul_swiglu_quant_apt")
    target_sources(op_host_aclnnExc PRIVATE
        sgl_grouped_matmul_swiglu_quant_def.cpp
    )
    add_ops_compile_options(
        OP_NAME SglGroupedMatmulSwigluQuant
        OPTIONS --cce-auto-sync=off
                -Wno-deprecated-declarations
                -Werror
    )
endif()

if(NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(
        OP_API_INDEPENDENT ON
        OP_API_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../op_api
        OPTYPE sgl_grouped_matmul_swiglu_quant ACLNNTYPE aclnn_exclude)
endif()
