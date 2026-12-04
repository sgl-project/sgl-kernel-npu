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
    pipe.InitBuffer(meta, 64);
    auto zero = zeros.Get<uint32_t>();
    Duplicate(zero, uint32_t(0), 32);
    PipeBarrier<PIPE_ALL>();
    GM_ADDR local = GetBaseWindAddrByRankId(context, data.rank, data.rank);
    DataCopy(Global(reinterpret_cast<__gm__ uint32_t *>(local + GetBlockIdx() * 128)), zero, 32);
    DataCopy(Global(reinterpret_cast<__gm__ uint32_t *>(state_ref + GetBlockIdx() * 32)), zero, 8);
    if (GetBlockIdx() == 0) {
        auto values = meta.Get<uint64_t>();
        for (uint32_t index = 0; index < 8; ++index)
            values.SetValue(index, uint64_t(0));
        PipeBarrier<PIPE_ALL>();
        for (uint32_t peer = 0; peer < data.peers; ++peer)
            values.SetValue(peer, reinterpret_cast<uint64_t>(GetBaseWindAddrByRankId(context, peer, data.rank)));
        uint64_t win = GetWinSize(context);
        uint64_t fit = win > kDataOffset ? (win - kDataOffset) / (2 * data.peers * kHeads * (kWidth + kRope) * 2) : 0;
        values.SetValue(4, win);
        values.SetValue(5, fit < data.capacity ? fit : data.capacity);
        values.SetValue(6, GetRankId(context));
        values.SetValue(7, GetRankDim(context));
        PipeBarrier<PIPE_ALL>();
        DataCopy(Global(reinterpret_cast<__gm__ uint64_t *>(windows)), values, 8);
    }
    PipeBarrier<PIPE_ALL>();
    client.Finalize();
}
