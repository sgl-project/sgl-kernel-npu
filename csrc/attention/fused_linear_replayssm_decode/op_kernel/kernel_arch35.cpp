// Licensed under the BSD 3-Clause License  (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "arch35/gdn.h"
#include "arch35/kda.h"
#include "tiling_data.h"
#include "kernel_operator.h"

using namespace AscendC;

namespace {

template <typename KernelT>
__aicore__ inline void RunAivKernel(
    const optiling::SglFusedLinearReplayssmDecodeTilingData &data, GM_ADDR mixedQkv, GM_ADDR a, GM_ADDR b,
    GM_ADDR aLog, GM_ADDR dtBias, GM_ADDR initialState, GM_ADDR dCache, GM_ADDR kCache, GM_ADDR gCache,
    GM_ADDR ssmStateIndices, GM_ADDR writePos, GM_ADDR forceFlush, GM_ADDR out, GM_ADDR stateRef,
    GM_ADDR dCacheRef, GM_ADDR kCacheRef, GM_ADDR gCacheRef, TPipe *pipe)
{
    KernelT op(data);
    op.Init(mixedQkv, a, b, aLog, dtBias, initialState, dCache, kCache, gCache, ssmStateIndices, writePos,
            forceFlush, out, stateRef, dCacheRef, kCacheRef, gCacheRef, pipe);
    op.Process();
}

}  // namespace

extern "C" __global__ __aicore__ void sgl_fused_linear_replayssm_decode(
    GM_ADDR mixedQkv, GM_ADDR a, GM_ADDR b, GM_ADDR aLog, GM_ADDR dtBias, GM_ADDR initialState, GM_ADDR dCache,
    GM_ADDR kCache, GM_ADDR gCache, GM_ADDR ssmStateIndices, GM_ADDR writePos, GM_ADDR forceFlush, GM_ADDR out,
    GM_ADDR stateRef, GM_ADDR dCacheRef, GM_ADDR kCacheRef, GM_ADDR gCacheRef, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    REGISTER_TILING_DEFAULT(optiling::SglFusedLinearReplayssmDecodeTilingData);
    GET_TILING_DATA(data, tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    if (TILING_KEY_IS(6)) {
        RunAivKernel<gdn_replayssm_arch35_detail::FusedLinearReplaySsmDecodeKernel<bfloat16_t, bfloat16_t>>(
            data, mixedQkv, a, b, aLog, dtBias, initialState, dCache, kCache, gCache, ssmStateIndices, writePos,
            forceFlush, out, stateRef, dCacheRef, kCacheRef, gCacheRef, &pipe);
    } else if (TILING_KEY_IS(5)) {
        RunAivKernel<gdn_replayssm_arch35_detail::FusedLinearReplaySsmDecodeKernel<float, float>>(
            data, mixedQkv, a, b, aLog, dtBias, initialState, dCache, kCache, gCache, ssmStateIndices, writePos,
            forceFlush, out, stateRef, dCacheRef, kCacheRef, gCacheRef, &pipe);
    } else if (TILING_KEY_IS(4)) {
        RunAivKernel<kda_replayssm_arch35_detail::FusedLinearReplaySsmDecodeKdaKernel<float, float>>(
            data, mixedQkv, a, b, aLog, dtBias, initialState, dCache, kCache, gCache, ssmStateIndices, writePos,
            forceFlush, out, stateRef, dCacheRef, kCacheRef, gCacheRef, &pipe);
    } else if (TILING_KEY_IS(3)) {
        RunAivKernel<kda_replayssm_arch35_detail::FusedLinearReplaySsmDecodeKdaKernel<bfloat16_t, bfloat16_t>>(
            data, mixedQkv, a, b, aLog, dtBias, initialState, dCache, kCache, gCache, ssmStateIndices, writePos,
            forceFlush, out, stateRef, dCacheRef, kCacheRef, gCacheRef, &pipe);
    } else if (TILING_KEY_IS(2)) {
        RunAivKernel<kda_replayssm_arch35_detail::FusedLinearReplaySsmDecodeKdaKernel<float, bfloat16_t>>(
            data, mixedQkv, a, b, aLog, dtBias, initialState, dCache, kCache, gCache, ssmStateIndices, writePos,
            forceFlush, out, stateRef, dCacheRef, kCacheRef, gCacheRef, &pipe);
    } else if (TILING_KEY_IS(0)) {
        RunAivKernel<gdn_replayssm_arch35_detail::FusedLinearReplaySsmDecodeKernel<float, bfloat16_t>>(
            data, mixedQkv, a, b, aLog, dtBias, initialState, dCache, kCache, gCache, ssmStateIndices, writePos,
            forceFlush, out, stateRef, dCacheRef, kCacheRef, gCacheRef, &pipe);
    }
}
