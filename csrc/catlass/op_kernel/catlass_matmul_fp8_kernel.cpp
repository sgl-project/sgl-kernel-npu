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

/* include file of catlass */
#include "catlass/arch/arch.hpp"
#include "catlass/catlass.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"
#include "catlass/status.hpp"

#include "lib/matmul_intf.h"
#include "lib/matrix/matmul/tiling.h"

#include "../utils/gemm/kernel/mm_wfp8a16.hpp"
#include "../utils/gemm/tile/cast_fp8_to_bf16_with_scale.hpp"
#include "../utils/gemm/block/block_mmad_pingpong_with_prologue_fp8_w8a16.hpp"
#include "../utils/gemm/dispatch_policy_ext.hpp"

using namespace Catlass;
using namespace matmul;

template <class L1TileShape, class L0TileShape, uint32_t ComputeLen, class BlockScheduler, bool UseStripReuse = false,
          uint32_t StripStages = 2>
__aicore__ inline void LaunchFP8MatmulKernel(GemmCoord const &problemShape, GM_ADDR deviceA, layout::RowMajor layoutA,
                                             GM_ADDR deviceB, layout::RowMajor layoutPrologueB, GM_ADDR deviceC,
                                             layout::RowMajor layoutC, GM_ADDR deviceScale,
                                             layout::RowMajor layoutScale, uint32_t groupSize, GM_ADDR deviceWorkspace)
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
    using MatmulKernel =
        std::conditional_t<UseStripReuse,
                           Gemm::Kernel::FP8W8A16MatmulStripReuse<BlockMmadOpt, void, BlockScheduler, StripStages>,
                           Gemm::Kernel::FP8W8A16Matmul<BlockMmadOpt, void, BlockScheduler>>;

    half deqScalar = 1.0;
    half deqZeroPoint = 0;
    typename MatmulKernel::Params params_{problemShape,    deviceA,     layoutA,   deviceB,
                                          layoutPrologueB, deviceC,     layoutC,   {{}, {deqScalar, deqZeroPoint}, {}},
                                          deviceScale,     layoutScale, groupSize, deviceWorkspace};
    MatmulKernel matmul_kernel;
    matmul_kernel(params_);
}

template <class L1TileShape, class L0TileShape, uint32_t ComputeLen, bool UseStripReuse = false,
          uint32_t StripStages = 2>
__aicore__ inline void LaunchFP8MatmulSplitKKernel(GemmCoord const &problemShape, GM_ADDR deviceA,
                                                   layout::RowMajor layoutA, GM_ADDR deviceB,
                                                   layout::RowMajor layoutPrologueB, GM_ADDR deviceC,
                                                   layout::RowMajor layoutC, GM_ADDR deviceScale,
                                                   layout::RowMajor layoutScale, uint32_t groupSize,
                                                   GM_ADDR deviceWorkspace, uint32_t splitK)
{
    using ArchTag = Arch::AtlasA2;
    constexpr bool ENABLE_UNIT_FLAG = true;
    using DispatchPolicy = Gemm::MmadAtlasA2PingPongWithPrologueBFP8<ENABLE_UNIT_FLAG>;

    using PrologueSrcType = Gemm::GemmType<int8_t, layout::RowMajor>;
    using PrologueDstType = Gemm::GemmType<bfloat16_t, layout::RowMajor>;
    using PrologueScaleType = Gemm::GemmType<float, layout::RowMajor>;
    using AType = Gemm::GemmType<bfloat16_t, layout::RowMajor>;
    using BType = PrologueDstType;
    using PartialCType = Gemm::GemmType<float, layout::RowMajor>;

    using PrologueA = void;
    using PrologueB = Gemm::Tile::TileCastFp8ToBf16WithScaleDequant<ArchTag, PrologueSrcType, PrologueDstType,
                                                                    PrologueScaleType, ComputeLen>;
    using TileCopy = Gemm::Tile::TileCopyWithPrologue<ArchTag, AType, BType, PartialCType, PrologueA, PrologueB>;
    using BlockMmadOpt =
        Gemm::Block::BlockMmad<DispatchPolicy, L1TileShape, L0TileShape, AType, BType, PartialCType, void, TileCopy>;
    using SplitKKernel =
        std::conditional_t<UseStripReuse,
                           Gemm::Kernel::FP8W8A16MatmulStripReuseSplitK<BlockMmadOpt, bfloat16_t, StripStages>,
                           Gemm::Kernel::FP8W8A16MatmulSplitK<BlockMmadOpt, bfloat16_t>>;

    half deqScalar = 1.0;
    half deqZeroPoint = 0;
    typename SplitKKernel::Params params_{problemShape,    deviceA,     layoutA,   deviceB,
                                          layoutPrologueB, deviceC,     layoutC,   {{}, {deqScalar, deqZeroPoint}, {}},
                                          deviceScale,     layoutScale, groupSize, deviceWorkspace,
                                          splitK};
    SplitKKernel splitk_kernel;
    splitk_kernel(params_);
}

extern "C" __global__ __aicore__ void catlass_fp8w8a16_matmul_bfloat16_t(GM_ADDR deviceA, GM_ADDR deviceB,
                                                                         GM_ADDR deviceScale,
                                                                         GM_ADDR deviceC,  // output
                                                                         GM_ADDR deviceWorkspace, uint32_t m,
                                                                         uint32_t n, uint32_t k)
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

    uint32_t aicCoreNum = AscendC::GetBlockNum();

    // Adaptive dispatch:
    // - Small-M (m <= 128): Split-K across K along 128-row scale boundaries to eliminate wave quantization waste.
    // - Prefill K <= 4096 (m >= 256): L2 double-buffered 128x256x256 B-strip reuse (<= 96 MB, 512B bursts).
    // - Prefill M == 256, 4096 < K <= 8192, N <= aicCoreNum * 256: 1-stage 128x256x256 B-strip reuse (<= 96 MB).
    // - Prefill M > 256, 4096 < K <= 8192: L2 double-buffered 256x128x256 B-strip reuse (<= 96 MB).
    // - Other shapes: dual-tile standard K-tile ping-pong.
    if (m <= 128) {
        if (n <= 3072) {
            uint32_t splitK = Gemm::Kernel::SelectFP8SplitK(m, n, k, 128, aicCoreNum);
            if (splitK > 1) {
                LaunchFP8MatmulSplitKKernel<GemmShape<128, 128, 256>, GemmShape<128, 128, 64>, 8 * 1024, false>(
                    problemShape, deviceA, layoutA, deviceB, layoutPrologueB, deviceC, layoutC, deviceScale,
                    layoutScale, groupSize, deviceWorkspace, splitK);
            } else {
                LaunchFP8MatmulKernel<GemmShape<256, 128, 256>, GemmShape<256, 128, 64>, 8 * 1024,
                                      Gemm::Block::GemmIdentityBlockSwizzle<3, 1>, false>(
                    problemShape, deviceA, layoutA, deviceB, layoutPrologueB, deviceC, layoutC, deviceScale,
                    layoutScale, groupSize, deviceWorkspace);
            }
        } else {
            uint32_t splitK = Gemm::Kernel::SelectFP8SplitK(m, n, k, 256, aicCoreNum);
            uint32_t nTiles = (n + 255u) / 256u;
            if (splitK > 1) {
                LaunchFP8MatmulSplitKKernel<GemmShape<128, 256, 256>, GemmShape<128, 256, 64>, 8 * 1024, false>(
                    problemShape, deviceA, layoutA, deviceB, layoutPrologueB, deviceC, layoutC, deviceScale,
                    layoutScale, groupSize, deviceWorkspace, splitK);
            } else if (nTiles >= aicCoreNum * 4u && k <= 8192) {
                LaunchFP8MatmulKernel<GemmShape<128, 128, 256>, GemmShape<128, 128, 64>, 16 * 1024,
                                      Gemm::Block::GemmIdentityBlockSwizzle<3, 1>, true, 2>(
                    problemShape, deviceA, layoutA, deviceB, layoutPrologueB, deviceC, layoutC, deviceScale,
                    layoutScale, groupSize, deviceWorkspace);
            } else {
                LaunchFP8MatmulKernel<GemmShape<128, 256, 256>, GemmShape<128, 256, 64>, 8 * 1024,
                                      Gemm::Block::GemmIdentityBlockSwizzle<3, 1>, false>(
                    problemShape, deviceA, layoutA, deviceB, layoutPrologueB, deviceC, layoutC, deviceScale,
                    layoutScale, groupSize, deviceWorkspace);
            }
        }
    } else if (m > 256 && n < 4096 && k <= 8192) {
        LaunchFP8MatmulKernel<GemmShape<256, 128, 256>, GemmShape<256, 128, 64>, 16 * 1024,
                              Gemm::Block::GemmIdentityBlockSwizzle<3, 1>, true, 2>(
            problemShape, deviceA, layoutA, deviceB, layoutPrologueB, deviceC, layoutC, deviceScale, layoutScale,
            groupSize, deviceWorkspace);
    } else if (m >= 2048 && n <= 4096 && k <= 8192) {
        LaunchFP8MatmulKernel<GemmShape<256, 128, 256>, GemmShape<256, 128, 64>, 16 * 1024,
                              Gemm::Block::GemmIdentityBlockSwizzle<3, 1>, true, 2>(
            problemShape, deviceA, layoutA, deviceB, layoutPrologueB, deviceC, layoutC, deviceScale, layoutScale,
            groupSize, deviceWorkspace);
    } else if (m >= 256 && n >= 4096 && k <= 4096) {
        LaunchFP8MatmulKernel<GemmShape<128, 256, 256>, GemmShape<128, 256, 64>, 16 * 1024,
                              Gemm::Block::GemmIdentityBlockSwizzle<3, 1>, true, 2>(
            problemShape, deviceA, layoutA, deviceB, layoutPrologueB, deviceC, layoutC, deviceScale, layoutScale,
            groupSize, deviceWorkspace);
    } else if (m == 256 && k <= 8192 && n <= aicCoreNum * 256) {
        LaunchFP8MatmulKernel<GemmShape<128, 256, 256>, GemmShape<128, 256, 64>, 16 * 1024,
                              Gemm::Block::GemmIdentityBlockSwizzle<3, 1>, true, 1>(
            problemShape, deviceA, layoutA, deviceB, layoutPrologueB, deviceC, layoutC, deviceScale, layoutScale,
            groupSize, deviceWorkspace);
    } else if (m > 256 && k <= 8192) {
        LaunchFP8MatmulKernel<GemmShape<256, 128, 256>, GemmShape<256, 128, 64>, 16 * 1024,
                              Gemm::Block::GemmIdentityBlockSwizzle<3, 1>, true, 2>(
            problemShape, deviceA, layoutA, deviceB, layoutPrologueB, deviceC, layoutC, deviceScale, layoutScale,
            groupSize, deviceWorkspace);
    } else if (m > 256 && k <= 32768) {
        uint32_t splitK = (k + 6399u) / 6400u;
        if (splitK < 2u) {
            splitK = 2u;
        }
        LaunchFP8MatmulSplitKKernel<GemmShape<128, 256, 256>, GemmShape<128, 256, 64>, 16 * 1024, true, 1>(
            problemShape, deviceA, layoutA, deviceB, layoutPrologueB, deviceC, layoutC, deviceScale, layoutScale,
            groupSize, deviceWorkspace, splitK);
    } else if (m >= 192 || n <= 3072) {
        LaunchFP8MatmulKernel<GemmShape<256, 128, 256>, GemmShape<256, 128, 64>, 8 * 1024,
                              Gemm::Block::GemmIdentityBlockSwizzle<3, 1>, false>(
            problemShape, deviceA, layoutA, deviceB, layoutPrologueB, deviceC, layoutC, deviceScale, layoutScale,
            groupSize, deviceWorkspace);
    } else {
        LaunchFP8MatmulKernel<GemmShape<128, 256, 256>, GemmShape<128, 256, 64>, 8 * 1024,
                              Gemm::Block::GemmIdentityBlockSwizzle<3, 1>, false>(
            problemShape, deviceA, layoutA, deviceB, layoutPrologueB, deviceC, layoutC, deviceScale, layoutScale,
            groupSize, deviceWorkspace);
    }
}
