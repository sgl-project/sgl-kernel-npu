// Licensed under the BSD 3-Clause License  (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <stdexcept>
#include "defines.h"
#include "common.h"
#include "torch_helper.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/cache_loc_assign.h"
#include "aclrtlaunch_cache_loc_assign.h"

namespace sglang {
namespace npu_kernel {

at::Tensor getTiling(const at::Tensor &reqPoolIndices, uint64_t rowSize, uint64_t poolSize, uint64_t cacheLocCount,
                     uint32_t &blockDim, bool isUpddate)
{
    auto batchSize = reqPoolIndices.sizes()[0];
    auto ascendcPlatform = platform_ascendc::PlatformAscendCManager::GetInstance();
    if (isUpddate) {
        blockDim = 1;  // todo: support mulitcore calculate for update
    } else {
        blockDim = ascendcPlatform->GetCoreNumAiv();
    }

    auto tilingBuffer =
        at::empty({sizeof(AssignCacheTillingData)}, at::TensorOptions().dtype(at::kByte).device(at::kCPU));
    AssignCacheTillingData *tillingData = reinterpret_cast<AssignCacheTillingData *>(tilingBuffer.data_ptr());
    tillingData->vcoreNum = blockDim;
    tillingData->poolSize = poolSize;
    tillingData->batchSize = batchSize;
    tillingData->rowNumNoTail = batchSize / (tillingData->vcoreNum);
    tillingData->tailNum = batchSize % (tillingData->vcoreNum);
    tillingData->rowSize = rowSize;

    if (reqPoolIndices.options().dtype() == at::kInt) {
        tillingData->key = 1;
        tillingData->reqInxBufferCount = host_utils::alinInt32Count(batchSize);
        tillingData->reqInxBufferSize = tillingData->reqInxBufferCount * sizeof(int32_t);
    } else if (reqPoolIndices.options().dtype() == at::kLong) {
        tillingData->key = 2;
        tillingData->reqInxBufferCount = host_utils::alinInt64Count(batchSize);
        tillingData->reqInxBufferSize = tillingData->reqInxBufferCount * sizeof(int64_t);
    }

    tillingData->tokenCountAlignInt32 = host_utils::alinInt32Count(MAX_STEP);
    tillingData->tokenColAlignInt32 = tillingData->tokenCountAlignInt32 * sizeof(int32_t);

    tillingData->offsetCountAlignInt64 = host_utils::alinInt64Count(batchSize);
    tillingData->offsetColAlignInt64 = tillingData->offsetCountAlignInt64 * sizeof(int64_t);

    // The kernel loads cacheLocSize int32 from out_cache_loc and stores them all back, so it has
    // to be the tensor's own length; batchSize * MAX_STEP overruns every caller that packs fewer
    // than MAX_STEP entries per row. The store puts back what the load read, so the overrun stays
    // silent until the tensor ends an allocator block whose neighbour is unmapped.
    tillingData->cacheLocSize = cacheLocCount;
    tillingData->cacheLocCountAlignInt32 = host_utils::alinInt32Count(tillingData->cacheLocSize);
    tillingData->cacheLocAlignInt32 = tillingData->cacheLocCountAlignInt32 * sizeof(int32_t);

    uint64_t ubSize;
    ascendcPlatform->GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    uint64_t ubBufferSizeToUse = tillingData->tokenColAlignInt32 + 3 * tillingData->offsetColAlignInt64 +
                                 3 * batchSize * sizeof(int32_t) + tillingData->cacheLocAlignInt32;
    if (ubBufferSizeToUse > ubSize) {
        throw std::invalid_argument("Batch size is too large, buffer is not enough to do calculate");
    }

    auto tilingTensor = TorchNpuHelper::CopyTensorHostToDevice(tilingBuffer);
    return tilingTensor;
}

HOST_API void checkParams(const at::Tensor &reqPoolIndices, const at::Tensor &tokenPool, const at::Tensor &startOffset,
                          const at::Tensor &endOffset, const at::Tensor &outCacheLoc)
{
    auto reqIdxType = reqPoolIndices.options().dtype();
    // The kernel addresses out_cache_loc as one flat int32 run of outCacheLoc.numel().
    TORCH_CHECK(outCacheLoc.is_contiguous(), "outCacheLoc must be contiguous");
    if ((reqIdxType != at::kInt && reqIdxType != at::kLong) || tokenPool.options().dtype() != at::kInt ||
        startOffset.options().dtype() != at::kLong || endOffset.options().dtype() != at::kLong ||
        outCacheLoc.options().dtype() != at::kInt) {
        SGL_LOG_ERROR("op[cache_loc_assign] unsupported dtype combo: reqPoolIndices=%s tokenPool=%s startOffset=%s "
                      "endOffset=%s outCacheLoc=%s",
                      c10::toString(reqIdxType).c_str(), c10::toString(tokenPool.scalar_type()).c_str(),
                      c10::toString(startOffset.scalar_type()).c_str(), c10::toString(endOffset.scalar_type()).c_str(),
                      c10::toString(outCacheLoc.scalar_type()).c_str());
        throw std::invalid_argument(
            "Only support inputTensor combo1: int64, int32, int64, int64, int32; combo2: "
            "int32, int32, int64, int64, int32");
    }
}

HOST_API at::Tensor cache_loc_assign(const at::Tensor &reqPoolIndices, const at::Tensor &tokenPool,
                                     const at::Tensor &startOffset, const at::Tensor &endOffset,
                                     const at::Tensor &outCacheLoc)
{
    SGL_LOG_DEBUG("op[cache_loc_assign] entry: reqPoolIndices=%s tokenPool=%s outCacheLoc=%s",
                  DescribeTensor(reqPoolIndices).c_str(), DescribeTensor(tokenPool).c_str(),
                  DescribeTensor(outCacheLoc).c_str());
    checkParams(reqPoolIndices, tokenPool, startOffset, endOffset, outCacheLoc);
    uint32_t blockDim;
    uint32_t cacheAssignMode = 0;
    at::Tensor tilingTensor = getTiling(reqPoolIndices, tokenPool.sizes()[1], tokenPool.sizes()[0],
                                        static_cast<uint64_t>(outCacheLoc.numel()), blockDim, false);

    EXEC_KERNEL_CMD(cache_loc_assign, blockDim, reqPoolIndices, tokenPool, startOffset, endOffset, outCacheLoc,
                    tilingTensor, cacheAssignMode);
    return tokenPool;
}

HOST_API at::Tensor cache_loc_update(const at::Tensor &reqPoolIndices, const at::Tensor &tokenPool,
                                     const at::Tensor &startOffset, const at::Tensor &endOffset,
                                     const at::Tensor &outCacheLoc)
{
    SGL_LOG_DEBUG("op[cache_loc_update] entry: reqPoolIndices=%s tokenPool=%s outCacheLoc=%s",
                  DescribeTensor(reqPoolIndices).c_str(), DescribeTensor(tokenPool).c_str(),
                  DescribeTensor(outCacheLoc).c_str());
    checkParams(reqPoolIndices, tokenPool, startOffset, endOffset, outCacheLoc);
    uint32_t blockDim;
    uint32_t cacheAssignMode = 1;
    at::Tensor tilingTensor = getTiling(reqPoolIndices, tokenPool.sizes()[1], tokenPool.sizes()[0],
                                        static_cast<uint64_t>(outCacheLoc.numel()), blockDim, true);

    EXEC_KERNEL_CMD(cache_loc_assign, blockDim, reqPoolIndices, tokenPool, startOffset, endOffset, outCacheLoc,
                    tilingTensor, cacheAssignMode);
    return outCacheLoc;
}

}  // namespace npu_kernel
}  // namespace sglang
