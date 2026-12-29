// Licensed under the BSD 3-Clause License  (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "kernel_operator.h"
#include <type_traits>

constexpr int32_t BUFFER_NUM = 2;
constexpr uint32_t BITS_PER_INT32 = 32;

template <typename T>
class KernelApplyTokenBitmask
{
public:
    __aicore__ inline KernelApplyTokenBitmask() {}

    __aicore__ inline void Init(GM_ADDR logitsGmAddr, GM_ADDR bitmaskGmAddr, uint32_t numRows, uint32_t vocabSize,
                                uint32_t logitsStride, uint32_t bitmaskStride, uint32_t baseRows, uint32_t extraCores,
                                uint32_t tileLength, uint32_t blockDim, uint32_t dtypeSize)
    {
        this->numRows = numRows;
        this->vocabSize = vocabSize;
        this->logitsStride = logitsStride;
        this->bitmaskStride = bitmaskStride;
        this->tileLength = tileLength;
        this->dtypeSize = dtypeSize;
        this->blockIdx = AscendC::GetBlockIdx();
        this->blockDim = blockDim;
        (void)baseRows;
        (void)extraCores;

        logitsGm.SetGlobalBuffer((__gm__ T *)logitsGmAddr);
        bitmaskGm.SetGlobalBuffer((__gm__ int32_t *)bitmaskGmAddr);

        // UB allocation per tile:
        // logitsQueue: tileLength * sizeof(T)
        // bitmaskQueue: (tileLength / 32) * sizeof(int32_t), min 8 elements
        // outQueueLogits: tileLength * sizeof(T)
        uint32_t bitmaskTileElems = tileLength / BITS_PER_INT32;
        if (bitmaskTileElems < 8) {
            bitmaskTileElems = 8;
        }

        pipe.InitBuffer(inQueueLogits, BUFFER_NUM, tileLength * sizeof(T));
        pipe.InitBuffer(inQueueBitmask, BUFFER_NUM, bitmaskTileElems * sizeof(int32_t));
        pipe.InitBuffer(outQueueLogits, BUFFER_NUM, tileLength * sizeof(T));
    }

    __aicore__ inline void Process()
    {
        uint32_t numTiles = (this->vocabSize + this->tileLength - 1) / this->tileLength;
        uint32_t totalWork = this->numRows * numTiles;

        for (uint32_t workIdx = this->blockIdx; workIdx < totalWork; workIdx += this->blockDim) {
            uint32_t batchId = workIdx / numTiles;
            uint32_t tileIdx = workIdx % numTiles;
            uint32_t offset = tileIdx * this->tileLength;
            uint32_t curTileLen = this->tileLength;
            if (offset + curTileLen > this->vocabSize) {
                curTileLen = this->vocabSize - offset;
            }
            CopyIn(batchId, offset, curTileLen);
            Compute(curTileLen);
            CopyOut(batchId, offset, curTileLen);
        }
    }

private:
    __aicore__ inline void CopyIn(uint32_t batchId, uint32_t vocabOffset, uint32_t curTileLen)
    {
        AscendC::LocalTensor<T> logitsLocal = inQueueLogits.AllocTensor<T>();
        uint32_t logitsGmOffset = batchId * this->logitsStride + vocabOffset;
        AscendC::DataCopy(logitsLocal, logitsGm[logitsGmOffset], curTileLen);
        inQueueLogits.EnQue(logitsLocal);

        AscendC::LocalTensor<int32_t> bitmaskLocal = inQueueBitmask.AllocTensor<int32_t>();
        uint32_t bitmaskGmOffset = batchId * this->bitmaskStride + vocabOffset / BITS_PER_INT32;
        uint32_t bitmaskElems = (curTileLen + BITS_PER_INT32 - 1) / BITS_PER_INT32;
        uint32_t alignedBitmaskElems = AlignUp(bitmaskElems, 8);
        AscendC::DataCopy(bitmaskLocal, bitmaskGm[bitmaskGmOffset], alignedBitmaskElems);
        inQueueBitmask.EnQue(bitmaskLocal);
    }

    __aicore__ inline void Compute(uint32_t curTileLen)
    {
        AscendC::LocalTensor<T> logitsLocal = inQueueLogits.DeQue<T>();
        AscendC::LocalTensor<int32_t> bitmaskLocal = inQueueBitmask.DeQue<int32_t>();
        AscendC::LocalTensor<T> outLocal = outQueueLogits.AllocTensor<T>();

        // Vectorized bitmask selection: bit 1 keeps logits, bit 0 writes -inf.
        // On little-endian Ascend, int32 bitmask has the exact same bit order as uint8 selMask.
        auto maskU8 = bitmaskLocal.ReinterpretCast<uint8_t>();
        if constexpr (std::is_same_v<T, bfloat16_t>) {
            union {
                uint16_t u16;
                half f16;
            } negInfBits;
            negInfBits.u16 = 0xFF80u;  // -inf in bfloat16
            auto logitsAsHalf = logitsLocal.template ReinterpretCast<half>();
            auto outAsHalf = outLocal.template ReinterpretCast<half>();
            AscendC::Select(outAsHalf, maskU8, logitsAsHalf, negInfBits.f16,
                            AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, curTileLen);
        } else {
            T negInf = static_cast<T>(-1.0f / 0.0f);
            AscendC::Select(outLocal, maskU8, logitsLocal, negInf,
                            AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, curTileLen);
        }

        outQueueLogits.EnQue(outLocal);
        inQueueLogits.FreeTensor(logitsLocal);
        inQueueBitmask.FreeTensor(bitmaskLocal);
    }

    __aicore__ inline void CopyOut(uint32_t batchId, uint32_t vocabOffset, uint32_t curTileLen)
    {
        AscendC::LocalTensor<T> outLocal = outQueueLogits.DeQue<T>();
        uint32_t outputGmOffset = batchId * this->logitsStride + vocabOffset;
        AscendC::DataCopy(logitsGm[outputGmOffset], outLocal, curTileLen);
        outQueueLogits.FreeTensor(outLocal);
    }

    __aicore__ inline uint32_t AlignUp(uint32_t value, uint32_t align)
    {
        return (value + align - 1) / align * align;
    }

private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::TPosition::VECIN, BUFFER_NUM> inQueueLogits;
    AscendC::TQue<AscendC::TPosition::VECIN, BUFFER_NUM> inQueueBitmask;
    AscendC::TQue<AscendC::TPosition::VECOUT, BUFFER_NUM> outQueueLogits;
    AscendC::GlobalTensor<T> logitsGm;
    AscendC::GlobalTensor<int32_t> bitmaskGm;

    uint32_t numRows;
    uint32_t vocabSize;
    uint32_t logitsStride;
    uint32_t bitmaskStride;
    uint32_t tileLength;
    uint32_t dtypeSize;
    uint32_t blockIdx;
    uint32_t blockDim;
};

extern "C" __global__ __aicore__ void apply_token_bitmask_fp16(GM_ADDR logits, GM_ADDR bitmask, uint32_t numRows,
                                                               uint32_t vocabSize, uint32_t logitsStride,
                                                               uint32_t bitmaskStride, uint32_t baseRows,
                                                               uint32_t extraCores, uint32_t tileLength,
                                                               uint32_t blockDim, uint32_t dtypeSize)
{
    KernelApplyTokenBitmask<half> op;
    op.Init(logits, bitmask, numRows, vocabSize, logitsStride, bitmaskStride, baseRows, extraCores, tileLength,
            blockDim, dtypeSize);
    op.Process();
}

extern "C" __global__ __aicore__ void apply_token_bitmask_fp32(GM_ADDR logits, GM_ADDR bitmask, uint32_t numRows,
                                                               uint32_t vocabSize, uint32_t logitsStride,
                                                               uint32_t bitmaskStride, uint32_t baseRows,
                                                               uint32_t extraCores, uint32_t tileLength,
                                                               uint32_t blockDim, uint32_t dtypeSize)
{
    KernelApplyTokenBitmask<float> op;
    op.Init(logits, bitmask, numRows, vocabSize, logitsStride, bitmaskStride, baseRows, extraCores, tileLength,
            blockDim, dtypeSize);
    op.Process();
}

extern "C" __global__ __aicore__ void apply_token_bitmask_bf16(GM_ADDR logits, GM_ADDR bitmask, uint32_t numRows,
                                                               uint32_t vocabSize, uint32_t logitsStride,
                                                               uint32_t bitmaskStride, uint32_t baseRows,
                                                               uint32_t extraCores, uint32_t tileLength,
                                                               uint32_t blockDim, uint32_t dtypeSize)
{
    KernelApplyTokenBitmask<bfloat16_t> op;
    op.Init(logits, bitmask, numRows, vocabSize, logitsStride, bitmaskStride, baseRows, extraCores, tileLength,
            blockDim, dtypeSize);
    op.Process();
}
