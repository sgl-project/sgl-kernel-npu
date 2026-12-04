#include "dcp_aiv_compute.h"
#include "dcp_aiv_gather_q_tiling.h"
extern "C" __global__ __aicore__ void sgl_dcp_aiv_gather_q(GM_ADDR q, GM_ADDR rope, GM_ADDR windows, GM_ADDR state,
                                                           GM_ADDR state_ref, GM_ADDR nope_out, GM_ADDR rope_out,
                                                           GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(optiling::SglDcpAivGatherQTilingData);
    GET_TILING_DATA(data, tiling);
    if (data.peers == 2)
        DcpAiv::Gather<2>(q, rope, nope_out, rope_out, windows, state_ref, data.rows, data.nt, data.nh, data.rt,
                          data.rh);
    else
        DcpAiv::Gather<4>(q, rope, nope_out, rope_out, windows, state_ref, data.rows, data.nt, data.nh, data.rt,
                          data.rh);
}
