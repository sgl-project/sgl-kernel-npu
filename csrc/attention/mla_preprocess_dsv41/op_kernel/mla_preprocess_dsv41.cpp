#define MLA_PROLOG_VERSION 3
#include "mla_preprocess_dsv41_mix.hpp"
#define MLAPO_DEVICE_CONFIG
#include "compact.h"

extern "C" __global__ __aicore__ void sgl_mla_preprocess_dsv41(GM_ADDR x, GM_ADDR qa, GM_ADDR qb, GM_ADDR qNorm,
                                                               GM_ADDR kvNorm, GM_ADDR cosGm, GM_ADDR sinGm,
                                                               GM_ADDR slots, GM_ADDR cache, GM_ADDR kv,
                                                               GM_ADDR weightScale, GM_ADDR query, GM_ADDR latent,
                                                               GM_ADDR current, GM_ADDR cacheRef, GM_ADDR workspace,
                                                               GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(Dsv41::CompactConfig);
    GET_TILING_DATA(payload, tiling);
    auto cfg = Dsv41::UnpackConfig(payload);
    if (TILING_KEY_IS(1)) {
        // Host validated separate NZ projections, INT8 WQB and cache-only KV.
        cfg.joint = 0;
        cfg.quant = 1;
        cfg.nz = 1;
        cfg.tiling.nzFirst = 1;
        cfg.returnKv = 0;
    } else if (!TILING_KEY_IS(0)) {
        return;
    }
    GM_ADDR userWorkspace = AscendC::GetUserWorkspace(workspace);
    AscendC::TPipe pipe;
    if ASCEND_IS_AIC {
        Dsv41::Cube cube;
        cube.Run(pipe, cfg, x, qa, qb, kv, latent, query, userWorkspace);
    }
    if ASCEND_IS_AIV {
        Dsv41::Vector vec;
        vec.Run(pipe, cfg, qNorm, kvNorm, cosGm, sinGm, slots, cacheRef, weightScale, latent, query, current,
                userWorkspace);
    }
}
