/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE.cann-packed-mla in the Python attention package for the full license.
 */

/*!
 * \file service_scatter_cache_arch35.h
 * \brief
 */

#ifndef SERVICE_SCATTER_CACHE_ARCH35_H
#define SERVICE_SCATTER_CACHE_ARCH35_H

#include "mla_prolog_comm_arch35.h"

namespace PackedMlaProlog
{
/**
 * @brief PA场景，将inputLocal中的数据scatter到cacheGm，支持ND和Nz cache
 * @param cacheGm 输出tensor
 *     ND [blockNum, blockSize, col]
 *     Nz [blockNum, ceil(col/col0), blockSize, col0]
 * @param inputLocal 输入tensor，[row, col]，一行对应一个token，只支持单行数据处理，row为1
 * @param scatterCacheParams 所需相关参数，包括
          blockSize KV blocks的大小
          paTokenIndex 待处理token在cache中的全局index，取值[0, blockNum*blockSize)
          row 待处理的行数
          col 待处理的列数，需满足32 bytes对齐
 */

struct ScatterCacheParams {
    int64_t blockSize;
    int64_t paTokenIdx;
    int64_t row;
    int64_t col;
    int64_t tokenStride;
    int64_t cacheStride0;
    int64_t seqLen;
    int64_t tokenIdx;
};

__aicore__ inline int64_t GetCacheOffset(int64_t tokenIdx, int64_t blkSize, int64_t tknStride, int64_t cacheStride)
{
    if (blkSize <= 0) {
        return tokenIdx * cacheStride;
    }
    int64_t blkIdx = tokenIdx / blkSize;
    int64_t idxInBlock = tokenIdx % blkSize;
    return blkIdx * cacheStride + idxInBlock * tknStride;
}

template <typename T, bool IS_NZ>
__aicore__ inline void ScatterCache(const GlobalTensor<T>& cacheGm, const LocalTensor<T>& inputLocal,
                                    const ScatterCacheParams& scatterCacheParams)
{
    if (scatterCacheParams.paTokenIdx < 0) {
        return;
    }
    if constexpr (!IS_NZ) {
        int64_t cacheOffset = GetCacheOffset(scatterCacheParams.paTokenIdx, scatterCacheParams.blockSize,
                                             scatterCacheParams.tokenStride, scatterCacheParams.cacheStride0);
        DataCopy(cacheGm[cacheOffset], inputLocal, scatterCacheParams.col);
    }
}
} // namespace PackedMlaProlog

#endif
