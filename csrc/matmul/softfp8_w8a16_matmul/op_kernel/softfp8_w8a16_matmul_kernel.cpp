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

#include "softfp8_w8a16_matmul_tiling.h"
#include "mm_wfp8a16.hpp"
#include "tile/cast_fp8_to_bf16_with_scale.hpp"
#include "block/block_mmad_pingpong_with_prologue_fp8_w8a16.hpp"
#include "dispatch_policy_ext.hpp"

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

extern "C" __global__ __aicore__ void sgl_softfp8_w8a16_matmul(GM_ADDR x, GM_ADDR weight, GM_ADDR scale, GM_ADDR y,
                                                               GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(optiling::SglSoftfp8W8a16MatmulTilingData);
    GET_TILING_DATA(tilingData, tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);

    GM_ADDR userWorkspace = AscendC::GetUserWorkspace(workspace);
    if (userWorkspace == nullptr) {
        return;
    }

    uint32_t m = tilingData.m;
    uint32_t n = tilingData.n;
    uint32_t k = tilingData.k;
    GemmCoord problemShape{m, n, k};
    uint32_t groupSize = 128;

    layout::RowMajor layoutA{m, k};
    layout::RowMajor layoutPrologueB{k, n};
    layout::RowMajor layoutC{m, n};

    uint32_t scaleRows = CeilDiv(static_cast<size_t>(k), groupSize);
    uint32_t scaleCols = CeilDiv(static_cast<size_t>(n), groupSize);
    layout::RowMajor layoutScale{scaleRows, scaleCols};

    switch (tilingData.dispatchMode) {
        case optiling::SOFTFP8_MM_SPLITK_128X128:
            LaunchFP8MatmulSplitKKernel<GemmShape<128, 128, 256>, GemmShape<128, 128, 64>, 8 * 1024, false>(
                problemShape, x, layoutA, weight, layoutPrologueB, y, layoutC, scale, layoutScale, groupSize,
                userWorkspace, tilingData.splitK);
            break;
        case optiling::SOFTFP8_MM_STANDARD_256X128:
            LaunchFP8MatmulKernel<GemmShape<256, 128, 256>, GemmShape<256, 128, 64>, 8 * 1024,
                                  Gemm::Block::GemmIdentityBlockSwizzle<3, 1>, false>(
                problemShape, x, layoutA, weight, layoutPrologueB, y, layoutC, scale, layoutScale, groupSize,
                userWorkspace);
            break;
        case optiling::SOFTFP8_MM_SPLITK_128X256:
            LaunchFP8MatmulSplitKKernel<GemmShape<128, 256, 256>, GemmShape<128, 256, 64>, 8 * 1024, false>(
                problemShape, x, layoutA, weight, layoutPrologueB, y, layoutC, scale, layoutScale, groupSize,
                userWorkspace, tilingData.splitK);
            break;
        case optiling::SOFTFP8_MM_STRIP2_128X128:
            LaunchFP8MatmulKernel<GemmShape<128, 128, 256>, GemmShape<128, 128, 64>, 16 * 1024,
                                  Gemm::Block::GemmIdentityBlockSwizzle<3, 1>, true, 2>(
                problemShape, x, layoutA, weight, layoutPrologueB, y, layoutC, scale, layoutScale, groupSize,
                userWorkspace);
            break;
        case optiling::SOFTFP8_MM_STRIP2_256X128:
            LaunchFP8MatmulKernel<GemmShape<256, 128, 256>, GemmShape<256, 128, 64>, 16 * 1024,
                                  Gemm::Block::GemmIdentityBlockSwizzle<3, 1>, true, 2>(
                problemShape, x, layoutA, weight, layoutPrologueB, y, layoutC, scale, layoutScale, groupSize,
                userWorkspace);
            break;
        case optiling::SOFTFP8_MM_STRIP2_128X256:
            LaunchFP8MatmulKernel<GemmShape<128, 256, 256>, GemmShape<128, 256, 64>, 16 * 1024,
                                  Gemm::Block::GemmIdentityBlockSwizzle<3, 1>, true, 2>(
                problemShape, x, layoutA, weight, layoutPrologueB, y, layoutC, scale, layoutScale, groupSize,
                userWorkspace);
            break;
        case optiling::SOFTFP8_MM_STRIP1_128X256:
            LaunchFP8MatmulKernel<GemmShape<128, 256, 256>, GemmShape<128, 256, 64>, 16 * 1024,
                                  Gemm::Block::GemmIdentityBlockSwizzle<3, 1>, true, 1>(
                problemShape, x, layoutA, weight, layoutPrologueB, y, layoutC, scale, layoutScale, groupSize,
                userWorkspace);
            break;
        case optiling::SOFTFP8_MM_STRIP1_SPLITK_128X256:
            LaunchFP8MatmulSplitKKernel<GemmShape<128, 256, 256>, GemmShape<128, 256, 64>, 16 * 1024, true, 1>(
                problemShape, x, layoutA, weight, layoutPrologueB, y, layoutC, scale, layoutScale, groupSize,
                userWorkspace, tilingData.splitK);
            break;
        case optiling::SOFTFP8_MM_STANDARD_128X256:
        default:
            LaunchFP8MatmulKernel<GemmShape<128, 256, 256>, GemmShape<128, 256, 64>, 8 * 1024,
                                  Gemm::Block::GemmIdentityBlockSwizzle<3, 1>, false>(
                problemShape, x, layoutA, weight, layoutPrologueB, y, layoutC, scale, layoutScale, groupSize,
                userWorkspace);
            break;
    }
}
