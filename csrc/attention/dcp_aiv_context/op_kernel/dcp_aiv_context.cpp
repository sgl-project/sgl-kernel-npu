#include "moe_distribute_base.h"
#include "lib/hccl/hccl.h"
#include "dcp_aiv_sync.h"
#include "dcp_aiv_context_tiling.h"
constexpr AscendC::HcclServerConfig kBootstrapConfig = {AscendC::CoreType::ON_AIV, 0};
extern "C" __global__ __aicore__ void sgl_dcp_aiv_context(GM_ADDR state, GM_ADDR state_ref, GM_ADDR windows,
                                                          GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(optiling::SglDcpAivContextTilingData);
    GET_TILING_DATA(data, tiling);
    auto *context = reinterpret_cast<__gm__ HcclOpParam *>(AscendC::GetHcclContext<AscendC::HCCL_GROUP_ID_0>());
    using namespace DcpAiv;
    TPipe pipe;
    // Complete the MC2 client lifecycle once before graph capture. The
    // per-layer gather/reduce kernels use AIV MTE and do not launch a server.
    AscendC::Hccl<AscendC::HcclServerType::HCCL_SERVER_TYPE_AICPU, kBootstrapConfig> client;
    client.InitV2(AscendC::GetHcclContext<AscendC::HCCL_GROUP_ID_0>(), &data.mc2InitTiling);
    TBuf<QuePosition::VECCALC> zeros, meta;
    pipe.InitBuffer(zeros, 128);
    pipe.InitBuffer(meta, 32);
    auto zero = zeros.Get<uint32_t>();
    Duplicate(zero, uint32_t(0), 32);
    PipeBarrier<PIPE_ALL>();
    GM_ADDR local = GetBaseWindAddrByRankId(context, data.rank, data.rank);
    for (uint32_t i = GetBlockIdx(); i < kBlocks * data.peers; i += kBlocks) {
        DataCopy(Global(reinterpret_cast<__gm__ uint32_t *>(local + i * 32)), zero, 8);
    }
    DataCopy(Global(reinterpret_cast<__gm__ uint32_t *>(state_ref + GetBlockIdx() * 32)), zero, 8);
    if (GetBlockIdx() == 0) {
        auto values = meta.Get<uint64_t>();
        // One metadata block, then a block-aligned array of peer pointers.
        auto table = Global(reinterpret_cast<__gm__ uint64_t *>(windows));
        values.SetValue(0, GetWinSize(context));
        values.SetValue(1, data.capacity);
        values.SetValue(2, GetRankId(context));
        values.SetValue(3, GetRankDim(context));
        PipeBarrier<PIPE_ALL>();
        DataCopy(table, values, 4);
        for (uint32_t base = 0; base < data.peers; base += 4) {
            PipeBarrier<PIPE_ALL>();
            for (uint32_t i = 0; i < 4; ++i) {
                uint32_t peer = base + i;
                uint64_t addr = peer < data.peers
                                    ? reinterpret_cast<uint64_t>(GetBaseWindAddrByRankId(context, peer, data.rank))
                                    : 0;
                values.SetValue(i, addr);
            }
            PipeBarrier<PIPE_ALL>();
            DataCopy(table[4 + base], values, 4);
        }
    }
    PipeBarrier<PIPE_ALL>();
    client.Finalize();
}
