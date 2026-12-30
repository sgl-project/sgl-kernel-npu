/**

This program is free software, you can redistribute it and/or modify.
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This file is a part of the CANN Open Software.
Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT
NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of the
software repository for the full text of the License.
*/
#ifndef CATLASS_GEMM_TILE_CAST_FP8_TO_BF16_WITH_SCALE_HPP
#define CATLASS_GEMM_TILE_CAST_FP8_TO_BF16_WITH_SCALE_HPP

#include "catlass/catlass.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/coord.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/helper.hpp"
#include "catlass/gemm/tile/tile_copy.hpp"
#include "tile_traits_with_scale.hpp"

namespace Catlass::Gemm::Tile {
template <class ArchTag, class SrcType_, class DstType_, class ScaleType_, uint32_t COMPUTE_LENGTH>
struct TileCastFp8ToBf16WithScaleDequant {
    using ElementSrc = typename SrcType_::Element;
    using ElementDst = typename DstType_::Element;
    using LayoutSrc = typename SrcType_::Layout;
    using LayoutDst = typename DstType_::Layout;
    using LayoutRowMajor = Catlass::layout::RowMajor;

    using ElementScale = typename ScaleType_::Element;
    using LayoutScale = typename ScaleType_::Layout;

    static_assert(std::is_same_v<LayoutSrc, layout::RowMajor> || std::is_same_v<LayoutSrc, layout::ColumnMajor>,
                  "Unsupported layout, only can be Row/Column Major.");
    static_assert(std::is_same_v<LayoutDst, LayoutSrc>, "layout src and dst must be the same.");

    static const uint32_t Alignment = 64;

    struct Params {
        half scalar;
        half zeroPoint;

        CATLASS_HOST_DEVICE
        Params() = default;

        CATLASS_HOST_DEVICE
        Params(half scalar_, half zeroPoint_)
        {
            scalar = scalar_;
            zeroPoint = zeroPoint_;
        }
    };

    CATLASS_DEVICE
    TileCastFp8ToBf16WithScaleDequant() {}

    CATLASS_DEVICE
    TileCastFp8ToBf16WithScaleDequant(Arch::Resource<ArchTag> const &resource, Params const &params_) : params(params_)
    {
        if constexpr (g_coreType == AscendC::AIV) {
            bufferOffset = 0;
            for (uint32_t i = 0; i < BUFFER_NUM; i++) {
                inputBuffer[i] = resource.ubBuf.template GetBufferByByte<ElementSrc>(bufferOffset);
                bufferOffset += COMPUTE_LENGTH * sizeof(ElementSrc);
            }
            for (uint32_t i = 0; i < BUFFER_NUM; i++) {
                outputBuffer[i] = resource.ubBuf.template GetBufferByByte<bfloat16_t>(bufferOffset);
                bufferOffset += COMPUTE_LENGTH * sizeof(bfloat16_t);
            }
            tmpFp32 = resource.ubBuf.template GetBufferByByte<float>(bufferOffset);
            bufferOffset += COMPUTE_LENGTH * sizeof(float);

            maskVec = resource.ubBuf.template GetBufferByByte<int16_t>(bufferOffset);
            bufferOffset += 128 * sizeof(int16_t);

            scaleCacheBuffer = resource.ubBuf.template GetBufferByByte<float>(bufferOffset);

            AscendC::Duplicate<int16_t>(maskVec, static_cast<int16_t>(0xBFFF), 128);
            pipe_barrier(PIPE_V);

            for (uint32_t i = 0; i < BUFFER_NUM; ++i) {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EventIdBuffer[i]);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EventIdBuffer[i]);
            }
        }
    }

    CATLASS_DEVICE
    ~TileCastFp8ToBf16WithScaleDequant()
    {
        if constexpr (g_coreType == AscendC::AIV) {
            for (uint32_t i = 0; i < BUFFER_NUM; ++i) {
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EventIdBuffer[i]);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EventIdBuffer[i]);
            }
        }
    }

    CATLASS_DEVICE
    void operator()(AscendC::GlobalTensor<ElementDst> gmDst, LayoutDst const &layoutDst,
                    AscendC::GlobalTensor<ElementSrc> gmSrc, LayoutSrc const &layoutSrc,
                    LayoutScale const &layoutScalePerGroup, uint32_t const &groupSize, uint32_t const OffsetK)
    {
        uint32_t scaleTileCols = layoutScalePerGroup.shape(1);
        uint32_t scaleTileColsUB = RoundUp<32 / sizeof(ElementScale), uint32_t>(scaleTileCols);

        uint32_t tilesNum, tileLen, srcStride, dstStride;
        if constexpr (std::is_same_v<LayoutSrc, layout::RowMajor>) {
            tilesNum = layoutSrc.shape(0);
            tileLen = layoutSrc.shape(1);
            srcStride = layoutSrc.stride(0);
            dstStride = layoutDst.stride(0);
        } else if constexpr (std::is_same_v<LayoutSrc, layout::ColumnMajor>) {
            tilesNum = layoutSrc.shape(1);
            tileLen = layoutSrc.shape(0);
            srcStride = layoutSrc.stride(1);
            dstStride = layoutDst.stride(1);
        }

        uint32_t subBlockNum = AscendC::GetSubBlockNum();
        uint32_t subBlockIdx = AscendC::GetSubBlockIdx();
        uint32_t tilesPerAiv = tilesNum / subBlockNum;
        uint32_t tilesRemain = tilesNum % subBlockNum;
        if (subBlockIdx < tilesRemain) {
            tilesPerAiv++;
        }

        uint64_t taskSrcOffset = subBlockIdx * tilesPerAiv * srcStride;
        uint64_t taskDstOffset = subBlockIdx * tilesPerAiv * dstStride;
        if (subBlockIdx >= tilesRemain) {
            taskSrcOffset += tilesRemain * srcStride;
            taskDstOffset += tilesRemain * dstStride;
        }

        uint32_t baseTileStart = OffsetK + subBlockIdx * tilesPerAiv;
        if (subBlockIdx >= tilesRemain) {
            baseTileStart += tilesRemain;
        }

        if (tilesPerAiv == 0 || tileLen == 0) {
            return;
        }

        uint32_t tileLenRoundFp8 = RoundUp<Alignment, uint32_t>(tileLen);
        uint32_t tilesInALoop = COMPUTE_LENGTH / tileLenRoundFp8;
        if (tilesInALoop == 0) {
            tilesInALoop = 1;
        }
        uint32_t totalLoops = CeilDiv(tilesPerAiv, tilesInALoop);

        const bool isContigDst = (tileLen == tileLenRoundFp8) && (dstStride == tileLen);
        const bool isContigSrc = (tileLen == tileLenRoundFp8) && (srcStride == tileLen);
        const bool isAligned2DSrc = !isContigSrc && ((tileLen & 31u) == 0) && ((srcStride & 31u) == 0) &&
                                    (((srcStride - tileLen) >> 5) <= 65535u) && (tilesInALoop <= 4095u);
        const bool hasTwoColGroups = (tileLen > groupSize);
        const uint8_t fp32RowStrideBlk = static_cast<uint8_t>((tileLenRoundFp8 * sizeof(float)) / BYTE_PER_BLK);

        // True software-pipelined MTE2 / V / MTE3 double-buffered loop:
        // Issue MTE2 prefetch for chunk 0, then inside the loop prefetch chunk (ldx+1) before waiting on ldx.
        IssueLoad(gmSrc, taskSrcOffset, srcStride, tileLen, tileLenRoundFp8, tilesInALoop, tilesPerAiv, totalLoops,
                  isContigSrc, isAligned2DSrc, 0, 0);

        for (uint32_t ldx = 0; ldx < totalLoops; ++ldx) {
            uint32_t cur = ldx & 1u;
            uint32_t nxt = cur ^ 1u;

            if (ldx + 1 < totalLoops) {
                IssueLoad(gmSrc, taskSrcOffset, srcStride, tileLen, tileLenRoundFp8, tilesInALoop, tilesPerAiv,
                          totalLoops, isContigSrc, isAligned2DSrc, ldx + 1, nxt);
            }

            uint32_t fullTileRounds = ldx * tilesInALoop;
            uint64_t dstOff = taskDstOffset + fullTileRounds * dstStride;
            uint32_t loadRep = tilesInALoop;
            if ((ldx == totalLoops - 1) && (tilesPerAiv % tilesInALoop != 0)) {
                loadRep = tilesPerAiv % tilesInALoop;
            }
            uint32_t validLen = tileLenRoundFp8 * loadRep;
            uint32_t num = RoundUp<128, uint32_t>(validLen);
            uint32_t baseRow = baseTileStart + fullTileRounds;

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EventIdBuffer[cur]);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EventIdBuffer[cur]);

            AscendC::LocalTensor<half> tmpHalf = outputBuffer[cur].template ReinterpretCast<half>();

            // 5-op workspace-free exact E4M3FN -> FP16 (val * 2^-8, exact for normals & subnormals)
            // All ops use Level-0 NORMAL mode (mask=128 for 16-bit, mask=64 for 32-bit) to eliminate CTRL switches.
            uint8_t rep128 = static_cast<uint8_t>(num >> 7);

            // 1. uint8 -> half (128 elems/repeat; src stride 4 blks, dst stride 8 blks)
            AscendC::Cast<half, uint8_t>(tmpHalf, inputBuffer[cur].template ReinterpretCast<uint8_t>(),
                                         AscendC::RoundMode::CAST_NONE, 128, rep128, {1, 1, 8, 4});
            // Release inputBuffer[cur] immediately so MTE2 can prefetch chunk (ldx+2) concurrently with V!
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EventIdBuffer[cur]);
            pipe_barrier(PIPE_V);

            // 2. +1024 places uint8 bits in low 8 bits of FP16 (0x6400 | b)
            AscendC::Adds<half>(tmpHalf, tmpHalf, static_cast<half>(1024.0f), 128, rep128, {1, 1, 8, 8});
            pipe_barrier(PIPE_V);

            // 3. ShiftLeft(8) -> [S | E(4) | M(3) | 00000000]
            AscendC::ShiftLeft<uint16_t>(tmpHalf.template ReinterpretCast<uint16_t>(),
                                         tmpHalf.template ReinterpretCast<uint16_t>(), static_cast<uint16_t>(8), 128,
                                         rep128, {1, 1, 8, 8});
            pipe_barrier(PIPE_V);

            // 4. Arithmetic ShiftRight(1) -> [S | S | E(4) | M(3) | 0000000]
            AscendC::ShiftRight<int16_t>(tmpHalf.template ReinterpretCast<int16_t>(),
                                         tmpHalf.template ReinterpretCast<int16_t>(), static_cast<int16_t>(1), 128,
                                         rep128, {1, 1, 8, 8});
            pipe_barrier(PIPE_V);

            // 5. Mask bit 14 -> [S | 0 | E(4) | M(3) | 0000000] = exact FP16 (fp8_val * 2^-8)
            AscendC::And<int16_t>(tmpHalf.template ReinterpretCast<int16_t>(),
                                  tmpHalf.template ReinterpretCast<int16_t>(), maskVec, 128, rep128,
                                  {1, 1, 1, 8, 8, 0});
            pipe_barrier(PIPE_V);

            // 6. FP16 -> FP32 (64 elems/repeat; split at 8192 to stay within uint8_t repeat <= 255)
            if (num <= 8192) {
                uint8_t rep64 = static_cast<uint8_t>(num >> 6);
                AscendC::Cast<float, half>(tmpFp32, tmpHalf, AscendC::RoundMode::CAST_NONE, 64, rep64, {1, 1, 8, 4});
            } else {
                uint8_t rep64Hi = static_cast<uint8_t>((num - 8192) >> 6);
                AscendC::Cast<float, half>(tmpFp32, tmpHalf, AscendC::RoundMode::CAST_NONE, 64, 128, {1, 1, 8, 4});
                AscendC::Cast<float, half>(tmpFp32[8192], tmpHalf[8192], AscendC::RoundMode::CAST_NONE, 64, rep64Hi,
                                           {1, 1, 8, 4});
            }
            pipe_barrier(PIPE_V);

            // 7. Apply exact FP32 blockwise weight scale * 256.0f
            uint32_t sRowStart = baseRow / groupSize;
            uint32_t sRowEnd = (baseRow + loadRep - 1) / groupSize;
            if (sRowStart == sRowEnd) {
                ApplyScaleSlice(0, loadRep, validLen, tileLenRoundFp8, fp32RowStrideBlk, sRowStart, scaleTileColsUB,
                                hasTwoColGroups);
            } else {
                uint32_t rowsRemain = loadRep;
                uint32_t localRow = 0;
                while (rowsRemain > 0) {
                    uint32_t curR = baseRow + localRow;
                    uint32_t rowsSlice = groupSize - (curR % groupSize);
                    if (rowsSlice > rowsRemain) {
                        rowsSlice = rowsRemain;
                    }
                    uint32_t sRow = curR / groupSize;
                    ApplyScaleSlice(localRow * tileLenRoundFp8, rowsSlice, rowsSlice * tileLenRoundFp8, tileLenRoundFp8,
                                    fp32RowStrideBlk, sRow, scaleTileColsUB, hasTwoColGroups);
                    localRow += rowsSlice;
                    rowsRemain -= rowsSlice;
                }
            }
            pipe_barrier(PIPE_V);

            // 8. FP32 -> BF16 (64 elems/repeat; split at 8192 to stay within uint8_t repeat <= 255)
            if (num <= 8192) {
                uint8_t rep64 = static_cast<uint8_t>(num >> 6);
                AscendC::Cast<bfloat16_t, float>(outputBuffer[cur], tmpFp32, AscendC::RoundMode::CAST_RINT, 64, rep64,
                                                 {1, 1, 4, 8});
            } else {
                uint8_t rep64Hi = static_cast<uint8_t>((num - 8192) >> 6);
                AscendC::Cast<bfloat16_t, float>(outputBuffer[cur], tmpFp32, AscendC::RoundMode::CAST_RINT, 64, 128,
                                                 {1, 1, 4, 8});
                AscendC::Cast<bfloat16_t, float>(outputBuffer[cur][8192], tmpFp32[8192], AscendC::RoundMode::CAST_RINT,
                                                 64, rep64Hi, {1, 1, 4, 8});
            }

            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EventIdBuffer[cur]);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EventIdBuffer[cur]);

            // UB -> GM workspace
            if (isContigDst) {
                AscendC::DataCopy(gmDst[dstOff], outputBuffer[cur], validLen);
            } else {
                AscendC::DataCopyExtParams dataCopyParams(
                    loadRep, tileLen * sizeof(ElementDst),
                    (tileLenRoundFp8 - tileLen) * sizeof(ElementDst) / BYTE_PER_C0,
                    (dstStride - tileLen) * sizeof(ElementDst), 0);
                AscendC::DataCopyPad(gmDst[dstOff], outputBuffer[cur], dataCopyParams);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EventIdBuffer[cur]);
        }
    }

    CATLASS_DEVICE
    void loadAllTileScales(uint32_t scaleGroupNumk, uint32_t scaleGroupNumN, uint32_t scaleStride,
                           AscendC::GlobalTensor<ElementScale> const gmScaleB)
    {
        AscendC::DataCopyParams copyScaleParams;
        copyScaleParams.blockCount = scaleGroupNumk;
        copyScaleParams.blockLen = scaleGroupNumN * sizeof(float);
        copyScaleParams.srcStride = (scaleStride - scaleGroupNumN) * sizeof(float);
        AscendC::DataCopyPadParams padScaleParams;
        AscendC::DataCopyPad(scaleCacheBuffer, gmScaleB, copyScaleParams, padScaleParams);
    }

private:
    CATLASS_DEVICE
    void ApplyScaleSlice(uint32_t elemOff, uint32_t rows, uint32_t sliceElems, uint32_t tileLenRoundFp8,
                         uint8_t fp32RowStrideBlk, uint32_t sRow, uint32_t scaleTileColsUB, bool hasTwoColGroups)
    {
        float s0 = scaleCacheBuffer.GetValue(sRow * scaleTileColsUB) * 256.0f;
        if (!hasTwoColGroups) {
            if (sliceElems <= 8192) {
                uint8_t rep = static_cast<uint8_t>(sliceElems >> 6);
                AscendC::Muls<float>(tmpFp32[elemOff], tmpFp32[elemOff], s0, 64, rep, {1, 1, 8, 8});
            } else {
                uint8_t repHi = static_cast<uint8_t>((sliceElems - 8192) >> 6);
                AscendC::Muls<float>(tmpFp32[elemOff], tmpFp32[elemOff], s0, 64, 128, {1, 1, 8, 8});
                AscendC::Muls<float>(tmpFp32[elemOff + 8192], tmpFp32[elemOff + 8192], s0, 64, repHi, {1, 1, 8, 8});
            }
        } else {
            float s1 = scaleCacheBuffer.GetValue(sRow * scaleTileColsUB + 1) * 256.0f;
            uint8_t rep = static_cast<uint8_t>(rows);
            AscendC::Muls<float>(tmpFp32[elemOff + 0], tmpFp32[elemOff + 0], s0, 64, rep,
                                 {1, 1, fp32RowStrideBlk, fp32RowStrideBlk});
            AscendC::Muls<float>(tmpFp32[elemOff + 64], tmpFp32[elemOff + 64], s0, 64, rep,
                                 {1, 1, fp32RowStrideBlk, fp32RowStrideBlk});
            AscendC::Muls<float>(tmpFp32[elemOff + 128], tmpFp32[elemOff + 128], s1, 64, rep,
                                 {1, 1, fp32RowStrideBlk, fp32RowStrideBlk});
            if (tileLenRoundFp8 > 192) {
                AscendC::Muls<float>(tmpFp32[elemOff + 192], tmpFp32[elemOff + 192], s1, 64, rep,
                                     {1, 1, fp32RowStrideBlk, fp32RowStrideBlk});
            }
        }
    }

    CATLASS_DEVICE
    void IssueLoad(AscendC::GlobalTensor<ElementSrc> const &gmSrc, uint64_t taskSrcOffset, uint32_t srcStride,
                   uint32_t tileLen, uint32_t tileLenRoundFp8, uint32_t tilesInALoop, uint32_t tilesPerAiv,
                   uint32_t totalLoops, bool isContigSrc, bool isAligned2DSrc, uint32_t ldx, uint32_t bufIdx)
    {
        uint32_t fullTileRounds = ldx * tilesInALoop;
        uint64_t srcOff = taskSrcOffset + fullTileRounds * srcStride;
        uint32_t loadRep = tilesInALoop;
        if ((ldx == totalLoops - 1) && (tilesPerAiv % tilesInALoop != 0)) {
            loadRep = tilesPerAiv % tilesInALoop;
        }
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EventIdBuffer[bufIdx]);
        if (isContigSrc) {
            AscendC::DataCopy(inputBuffer[bufIdx], gmSrc[srcOff], tileLenRoundFp8 * loadRep);
        } else if (isAligned2DSrc) {
            AscendC::DataCopyParams copyParams(static_cast<uint16_t>(loadRep), static_cast<uint16_t>(tileLen >> 5),
                                               static_cast<uint16_t>((srcStride - tileLen) >> 5),
                                               static_cast<uint16_t>((tileLenRoundFp8 - tileLen) >> 5));
            AscendC::DataCopy(inputBuffer[bufIdx], gmSrc[srcOff], copyParams);
        } else {
            AscendC::DataCopyExtParams dataCopyParamsIn(
                loadRep, tileLen * sizeof(ElementSrc), (srcStride - tileLen) * sizeof(ElementSrc),
                (tileLenRoundFp8 - tileLen) * sizeof(ElementSrc) / BYTE_PER_BLK, 0);
            AscendC::DataCopyPadExtParams<ElementSrc> padParams(false, 0, 0, 0);
            AscendC::DataCopyPad(inputBuffer[bufIdx], gmSrc[srcOff], dataCopyParamsIn, padParams);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EventIdBuffer[bufIdx]);
    }

    static const uint32_t BUFFER_NUM = 2;
    AscendC::LocalTensor<ElementSrc> inputBuffer[BUFFER_NUM];
    AscendC::LocalTensor<bfloat16_t> outputBuffer[BUFFER_NUM];
    AscendC::LocalTensor<float> tmpFp32;
    AscendC::LocalTensor<int16_t> maskVec;
    AscendC::LocalTensor<float> scaleCacheBuffer;
    int32_t EventIdBuffer[BUFFER_NUM] = {EVENT_ID0, EVENT_ID1};
    uint32_t bufferOffset = 0;

    Params params;
};
}  // namespace Catlass::Gemm::Tile

#endif  // CATLASS_GEMM_TILE_CAST_FP8_TO_BF16_WITH_SCALE_HPP
