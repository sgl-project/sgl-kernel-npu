// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Licensed under the BSD 3-Clause License.
#ifndef SGL_KERNEL_NPU_FUSED_COPY_SFA_TILING_DATA_H
#define SGL_KERNEL_NPU_FUSED_COPY_SFA_TILING_DATA_H

#include <cstddef>
#include <cstdint>

#include "../sparse_flash_attention/op_kernel/sparse_flash_attention_tiling_data.h"

// The shared SFA tiler serializes the prefix. Both the host and kernel use the
// matching device layout followed by the CopySFA-specific fields.
struct alignas(8) FusedCopySfaTilingData {
    SparseFlashAttentionBaseParamsMla baseParams;
    SparseFlashAttentionSplitKVParamsMla splitKVParams;
    SparseFlashAttentionSingleCoreParamsMla singleCoreParams;
    SparseFlashAttentionSingleCoreTensorSizeMla singleCoreTensorSize;
    SparseFlashAttentionInnerSplitParams innerSplitParams;
    uint32_t copyCap;
    uint32_t missCap;
    uint32_t hbmMaxBlockNum;
    uint32_t dramMaxBlockNum;
    uint32_t fullVisible;
    uint32_t residentRefreshTail;
    uint32_t residentEnabled;
    uint32_t residentRows;
    uint32_t residentContext;
    uint32_t residentHostRows;
    uint32_t residentCurrentRows;
    uint32_t residentHbmPages;
    uint32_t splitHost;
};

static_assert(offsetof(FusedCopySfaTilingData, splitKVParams) ==
              offsetof(SparseFlashAttentionTilingDataMla, splitKVParams));
static_assert(offsetof(FusedCopySfaTilingData, singleCoreParams) ==
              offsetof(SparseFlashAttentionTilingDataMla, singleCoreParams));
static_assert(offsetof(FusedCopySfaTilingData, singleCoreTensorSize) ==
              offsetof(SparseFlashAttentionTilingDataMla, singleCoreTensorSize));
static_assert(offsetof(FusedCopySfaTilingData, innerSplitParams) ==
              offsetof(SparseFlashAttentionTilingDataMla, innerSplitParams));
static_assert(offsetof(FusedCopySfaTilingData, copyCap) == sizeof(SparseFlashAttentionTilingDataMla));

#endif  // SGL_KERNEL_NPU_FUSED_COPY_SFA_TILING_DATA_H
