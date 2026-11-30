// Licensed under the BSD 3-Clause License (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

/* include file of ascendc */
#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "lib/matrix/matmul/tiling.h"

/* include file of catlass */
#include "catlass/arch/arch.hpp"
#include "catlass/catlass.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"
#include "catlass/status.hpp"

#include "../utils/gemm/kernel/gmm_wfp8a16.hpp"
#include "../utils/gemm/tile/cast_fp8_to_bf16_with_scale.hpp"
#include "../utils/gemm/block/block_mmad_pingpong_with_prologue_fp8_w8a16.hpp"
#include "../utils/gemm/dispatch_policy_ext.hpp"

using namespace Catlass;
using namespace matmul;

template <class L1TileShape, class L0TileShape, uint32_t ComputeLen, bool UseStripReuse = false,
          uint32_t StripStages = 2>
__aicore__ inline void LaunchFP8GmmKernel(GemmCoord const &problemShape, uint32_t problemCount, GM_ADDR deviceGroupList,
                                          GM_ADDR deviceA, layout::RowMajor layoutA, GM_ADDR deviceB,
                                          layout::RowMajor layoutPrologueB, GM_ADDR deviceC, layout::RowMajor layoutC,
                                          GM_ADDR deviceScale, layout::RowMajor layoutScale, uint32_t groupSize,
                                          GM_ADDR deviceWorkspace)
{
    using ArchTag = Arch::AtlasA2;
    constexpr bool ENABLE_UNIT_FLAG = true;
    using DispatchPolicy = Gemm::MmadAtlasA2PingPongWithPrologueBFP8<ENABLE_UNIT_FLAG>;

    using PrologueSrcType = Gemm::GemmType<int8_t, layout::RowMajor>;
    using PrologueDstType = Gemm::GemmType<bfloat16_t, layout::RowMajor>;
    using PrologueScaleType = Gemm::GemmType<float, layout::RowMajor>;
    using AType = Gemm::GemmType<bfloat16_t, layout::RowMajor>;
    using BType = PrologueDstType;
    using CType = Gemm::GemmType<bfloat16_t, layout::RowMajor>;

    using PrologueA = void;
    using PrologueB = Gemm::Tile::TileCastFp8ToBf16WithScaleDequant<ArchTag, PrologueSrcType, PrologueDstType,
                                                                    PrologueScaleType, ComputeLen>;
    using TileCopy = Gemm::Tile::TileCopyWithPrologue<ArchTag, AType, BType, CType, PrologueA, PrologueB>;
    using BlockMmadOpt =
        Gemm::Block::BlockMmad<DispatchPolicy, L1TileShape, L0TileShape, AType, BType, CType, void, TileCopy>;

    using BlockScheduler = typename Gemm::Block::GemmIdentityBlockSwizzle<3, 1>;
    using MatmulKernel = std::conditional_t<
        UseStripReuse,
        Gemm::Kernel::GroupedMatmulSliceMFP8W8A16StripReuse<BlockMmadOpt, void, BlockScheduler, int64_t, StripStages>,
        Gemm::Kernel::GroupedMatmulSliceMFP8W8A16<BlockMmadOpt, void, BlockScheduler, int64_t>>;

    half deqScalar = 1.0;
    half deqZeroPoint = 0.0;
    typename MatmulKernel::Params params_{
        problemShape, problemCount,    deviceGroupList, deviceA,        layoutA,
        deviceB,      layoutPrologueB, deviceC,         layoutC,        {{}, {deqScalar, deqZeroPoint}, {}},
        deviceScale,  layoutScale,     groupSize,       deviceWorkspace};
    MatmulKernel matmul_kernel;
    matmul_kernel(params_);
}

extern "C" __global__ __aicore__ void catlass_fp8w8a16_gmm_bfloat16_t(GM_ADDR deviceA, GM_ADDR deviceB,
                                                                      GM_ADDR deviceScale, GM_ADDR deviceGroupList,
                                                                      GM_ADDR deviceC, GM_ADDR deviceWorkspace,
                                                                      uint32_t g, uint32_t m, uint32_t n, uint32_t k)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);

    GemmCoord problemShape{m, n, k};
    uint32_t groupSize = 128;

    layout::RowMajor layoutA{m, k};
    layout::RowMajor layoutPrologueB{k, n};
    layout::RowMajor layoutC{m, n};

    uint32_t scale_rows = CeilDiv(static_cast<size_t>(k), groupSize);
    uint32_t scale_cols = CeilDiv(static_cast<size_t>(n), groupSize);
    layout::RowMajor layoutScale{scale_rows, scale_cols};

    // Adaptive dispatch (capped at <= 96 MB strip workspace to prevent L2 spill):
    // - K <= 4096: 2-stage 128x256x256 L2 B-strip reuse with descending-M LPT scheduling and async prefetch.
    // - 4096 < K <= 8192: 1-stage 128x256x256 L2 B-strip reuse (<= 96 MB, zero L2 spill, 4x heavy-expert reuse).
    // - K > 8192: 128x256x256 standard K-tile ping-pong.
    if (k <= 4096) {
        LaunchFP8GmmKernel<GemmShape<128, 256, 256>, GemmShape<128, 256, 64>, 8 * 1024, true, 2>(
            problemShape, g, deviceGroupList, deviceA, layoutA, deviceB, layoutPrologueB, deviceC, layoutC, deviceScale,
            layoutScale, groupSize, deviceWorkspace);
    } else if (k <= 8192) {
        LaunchFP8GmmKernel<GemmShape<128, 256, 256>, GemmShape<128, 256, 64>, 8 * 1024, true, 1>(
            problemShape, g, deviceGroupList, deviceA, layoutA, deviceB, layoutPrologueB, deviceC, layoutC, deviceScale,
            layoutScale, groupSize, deviceWorkspace);
    } else {
        LaunchFP8GmmKernel<GemmShape<128, 256, 256>, GemmShape<128, 256, 64>, 8 * 1024, false>(
            problemShape, g, deviceGroupList, deviceA, layoutA, deviceB, layoutPrologueB, deviceC, layoutC, deviceScale,
            layoutScale, groupSize, deviceWorkspace);
    }
}
