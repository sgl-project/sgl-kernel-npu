// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"
#include "indexer_quant_cache_packed_tiling.h"

#if (__CCE_AICORE__ == 310)
#include "arch35/indexer_quant_cache_fp8.h"
#else
#include "arch22/indexer_quant_cache_int8.h"
#endif

extern "C" __global__ __aicore__ void sgl_indexer_quant_cache_packed(
    GM_ADDR x, GM_ADDR slots, GM_ADDR cache, GM_ADDR cacheRef, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(optiling::IndexerQuantCachePackedTilingData);
    GET_TILING_DATA(data, tiling);
#if (__CCE_AICORE__ == 310)
    indexer_cache::arch35::IndexerQuantCacheFp8(x, slots, cacheRef, data.tokens, data.pages, data.rows);
#else
    indexer_cache::arch22::IndexerQuantCacheInt8(x, slots, cacheRef, data.tokens, data.pages, data.rows);
#endif
}
