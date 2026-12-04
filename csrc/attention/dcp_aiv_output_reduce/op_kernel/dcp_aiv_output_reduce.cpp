#include "dcp_aiv_compute.h"
#include "dcp_aiv_output_reduce_tiling.h"
extern "C" __global__ __aicore__ void sgl_dcp_aiv_output_reduce(GM_ADDR output, GM_ADDR maxima, GM_ADDR sums,
                                                                GM_ADDR windows, GM_ADDR state, GM_ADDR state_ref,
                                                                GM_ADDR result, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(optiling::SglDcpAivOutputReduceTilingData);
    GET_TILING_DATA(data, tiling);
    if (data.peers == 2)
        DcpAiv::Reduce<2>(output, maxima, sums, result, windows, state_ref, data.rows);
    else
        DcpAiv::Reduce<4>(output, maxima, sums, result, windows, state_ref, data.rows);
}
