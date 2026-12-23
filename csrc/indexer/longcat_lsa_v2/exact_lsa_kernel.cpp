#include "kernel_operator.h"
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 310
#include "lib/matmul_intf.h"

struct LIV2TilingData {
    uint32_t usedCoreNum;
    uint32_t bSize;
    uint32_t gSize;
    uint32_t s2Size;
    uint32_t s1Size;
    uint32_t maskMode;
    uint32_t blockSize;
    uint32_t maxBlockNumPerBatch;
    uint32_t topk;
    uint32_t cmpRatio;
    bool batchSupperFlag;
    uint64_t keyStride0;
    bool returnValue;
};

using namespace AscendC;
#include "legacy_reduction.h"
#define BatchMulWeightAndReduceSum BatchLegacyMulWeightAndReduceSum
#include "arch35/lightning_indexer_v2_kernel_arch35.h"
#undef BatchMulWeightAndReduceSum
#endif

extern "C" __global__ __aicore__ void longcat_lsa_v2_exact(GM_ADDR q, GM_ADDR k, GM_ADDR weights, GM_ADDR qEnds,
                                                           GM_ADDR lengths, GM_ADDR table, GM_ADDR metadata,
                                                           GM_ADDR indices, GM_ADDR values, GM_ADDR workspace,
                                                           uint32_t batch, uint32_t width, uint32_t page,
                                                           uint32_t tableWidth, uint32_t maxKeyTokens, uint32_t topk)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 310
    using Layout = LIV2Common::LI_V2_LAYOUT;
    using Type = LIV2Common::LIV2Type<bfloat16_t, bfloat16_t, int32_t, float, uint32_t, true, Layout::TND,
                                      Layout::PA_BBND, true>;
    LIV2TilingData tile{static_cast<uint32_t>(AscendC::GetBlockNum()),
                        batch,
                        32,
                        maxKeyTokens,
                        width,
                        3,
                        page,
                        tableWidth,
                        topk,
                        1,
                        true,
                        page * 128,
                        true};
    AscendC::TPipe pipe;
    LIV2Kernel::LightningIndexerV2Kernel<Type> kernel;
    kernel.Init(q, k, weights, qEnds, nullptr, nullptr, lengths, nullptr, table, nullptr, metadata, indices, values,
                workspace, &tile, &pipe);
    kernel.Process();
#endif
}
