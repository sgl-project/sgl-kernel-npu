#include "kernel_operator.h"

#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 310
#include "lightning_indexer_v2_metadata.h"

namespace {
using namespace AscendC;
using namespace optiling;

constexpr uint32_t kCores = 28;
constexpr uint32_t kQueriesPerGroup = 4;
constexpr uint32_t kHistoryTile = 128;
constexpr uint32_t kMaxGroups = 32;

__aicore__ inline uint32_t Tiles(uint32_t history, uint32_t width, uint32_t group)
{
    uint32_t visible = history - width + (group + 1) * kQueriesPerGroup;
    if (visible > history) {
        visible = history;
    }
    return (visible + kHistoryTile - 1) / kHistoryTile;
}

__aicore__ inline void Calculate(GM_ADDR lengths, GM_ADDR result, uint32_t batch, uint32_t width)
{
    GlobalTensor<int32_t> historyLengths, output;
    historyLengths.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(lengths));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(result));

    TPipe pipe;
    TBuf<TPosition::VECCALC> buffer;
    pipe.InitBuffer(buffer, LI_V2_METADATA_TOTAL_SIZE * sizeof(int32_t));
    auto metadata = buffer.Get<int32_t>();
    for (uint32_t i = 0; i < LI_V2_METADATA_TOTAL_SIZE; ++i) {
        metadata.SetValue(i, 0);
    }

    uint32_t groupsPerRequest = (width + kQueriesPerGroup - 1) / kQueriesPerGroup;
    uint32_t groups = batch * groupsPerRequest;
    uint32_t prefix[kMaxGroups + 1];
    uint32_t slot[kMaxGroups];
    uint32_t fragments[kMaxGroups];
    prefix[0] = 0;
    for (uint32_t index = 0; index < groups; ++index) {
        uint32_t request = index / groupsPerRequest;
        uint32_t history = historyLengths.GetValue(request);
        prefix[index + 1] = prefix[index] + Tiles(history, width, index % groupsPerRequest);
        fragments[index] = 0;
        slot[index] = 0;
    }

    const uint32_t count = prefix[groups];
    const uint32_t usedCores = count < kCores ? count : kCores;
    if (usedCores > 0) {
        uint32_t chunk = count / usedCores;
        uint32_t remainder = count % usedCores;
        uint32_t group = 0;
        uint32_t tile = 0;
        uint32_t nextSlot = 0;
        for (uint32_t core = 0; core < usedCores; ++core) {
            uint32_t first = tile;
            uint32_t start = group;
            uint32_t end = first + chunk + (core < remainder ? 1 : 0);
            while (prefix[group + 1] < end) {
                ++group;
            }
            uint32_t workspaceStart = nextSlot;
            for (uint32_t index = start; index <= group; ++index) {
                bool partial =
                    (index == start && first != prefix[index]) || (index == group && end != prefix[index + 1]);
                if (partial) {
                    if (fragments[index] == 0) {
                        slot[index] = nextSlot;
                    }
                    ++fragments[index];
                    ++nextSlot;
                }
            }
            uint32_t base = core * LI_V2_METADATA_SIZE;
            metadata.SetValue(base + LI_V2_CORE_ENABLE_INDEX, 1);
            metadata.SetValue(base + LI_V2_BN2_START_INDEX, start / groupsPerRequest);
            metadata.SetValue(base + LI_V2_M_START_INDEX, start % groupsPerRequest);
            metadata.SetValue(base + LI_V2_S2_START_INDEX, first - prefix[start]);
            metadata.SetValue(base + LI_V2_BN2_END_INDEX, group / groupsPerRequest);
            metadata.SetValue(base + LI_V2_M_END_INDEX, group % groupsPerRequest);
            metadata.SetValue(base + LI_V2_S2_END_INDEX, end - prefix[group]);
            metadata.SetValue(base + LI_V2_FIRST_LD_V2_DATA_WORKSPACE_IDX_INDEX, workspaceStart);
            if (end == prefix[group + 1]) {
                ++group;
            }
            tile = end;
        }

        uint32_t mergeCore = 0;
        for (uint32_t index = 0; index < groups; ++index) {
            if (fragments[index] < 2) {
                continue;
            }
            uint32_t request = index / groupsPerRequest;
            uint32_t queryGroup = index % groupsPerRequest;
            uint32_t groupRows = width - queryGroup * kQueriesPerGroup;
            if (groupRows > kQueriesPerGroup) {
                groupRows = kQueriesPerGroup;
            }
            for (uint32_t start = 0; start < groupRows; start += 2) {
                uint32_t remaining = groupRows - start;
                uint32_t base = AIC_CORE_MAX_NUM * LI_V2_METADATA_SIZE + mergeCore * LD_V2_METADATA_SIZE;
                metadata.SetValue(base + LD_V2_CORE_ENABLE_INDEX, 1);
                metadata.SetValue(base + LD_V2_BN2_IDX_INDEX, request);
                metadata.SetValue(base + LD_V2_M_IDX_INDEX, queryGroup);
                metadata.SetValue(base + LD_V2_WORKSPACE_IDX_INDEX, slot[index]);
                metadata.SetValue(base + LD_V2_WORKSPACE_NUM_INDEX, fragments[index]);
                metadata.SetValue(base + LD_V2_M_START_INDEX, start);
                metadata.SetValue(base + LD_V2_M_NUM_INDEX, remaining < 2 ? remaining : 2);
                ++mergeCore;
            }
        }
    }
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    DataCopy(output, metadata, LI_V2_METADATA_TOTAL_SIZE);
}
}  // namespace
#endif

extern "C" __global__ __aicore__ void longcat_lsa_decode_metadata(GM_ADDR lengths, GM_ADDR result, uint32_t batch,
                                                                  uint32_t width)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 310
    Calculate(lengths, result, batch, width);
#endif
}
