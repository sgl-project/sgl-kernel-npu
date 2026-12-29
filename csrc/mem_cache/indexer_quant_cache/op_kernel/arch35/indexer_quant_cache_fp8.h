// SPDX-License-Identifier: Apache-2.0
// Ascend 950. Fixed width BF16 -> E4M3, one unrounded FP32 scale per token.
#include "kernel_operator.h"
#pragma once
#include "../indexer_quant_cache_packed_tiling.h"

namespace iq8 {
using namespace AscendC;
constexpr uint32_t DIM = 128;
constexpr uint32_t PAGE = indexer_cache::kPageSize;
constexpr uint32_t GROUP = indexer_cache::kFp8Group;
constexpr uint32_t TILE = indexer_cache::kFp8Tile;
constexpr uint32_t SCALE_STRIDE = 32 / sizeof(float);  // one aligned UB block per token
static_assert(GROUP >= 8 && GROUP <= PAGE && PAGE % GROUP == 0);
constexpr uint32_t PAGE_BYTES = PAGE * (DIM + sizeof(float));

namespace vec {
using namespace AscendC::Reg;
using AscendC::Reg::MaskReg;
using AscendC::Reg::RegTensor;
constexpr CastTrait UP = {RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr CastTrait DOWN = {RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr DivSpecificMode DIV_MODE = {MaskMergeMode::ZEROING, false};

__simd_callee__ inline void LoadHalfRow(RegTensor<float>& x, RegTensor<float>& magnitude,
                                        __ubuf__ bfloat16_t* addr, MaskReg full)
{
    RegTensor<bfloat16_t> raw;
    RegTensor<float> test;
    MaskReg finite;
    LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(raw, addr);
    Cast<float, bfloat16_t, UP>(x, raw, full);
    Muls(test, x, 0.0f, full);
    Compare<float, CMPMODE::EQ>(finite, test, test, full);
    Abs(magnitude, x, finite);
}

__simd_callee__ inline void SaveHalfRow(__ubuf__ fp8_e4m3fn_t* addr, RegTensor<float>& x,
                                       RegTensor<float>& inv, MaskReg full)
{
    RegTensor<float> q, test;
    RegTensor<fp8_e4m3fn_t> out;
    MaskReg special;
    Mul(q, x, inv, full);
    Muls(test, q, 0.0f, full);
    Compare<float, CMPMODE::NE>(special, test, test, full);
    Select(q, x, q, special);
    Cast<fp8_e4m3fn_t, float, DOWN>(out, q, full);
    StoreAlign<fp8_e4m3fn_t, StoreDist::DIST_PACK4_B32>(addr, out, full);
}

// Keep just the first lane of each aligned UB block. A scales row and a
// contiguous run can use the same source without a second packed scale store.
__simd_vf__ inline void Quantize(__ubuf__ bfloat16_t* input, __ubuf__ fp8_e4m3fn_t* k,
                                __ubuf__ float* scales, uint16_t rows)
{
    MaskReg full = CreateMask<float>();
    MaskReg lane = CreateMask<float, MaskPattern::VL1>();
    RegTensor<float> one, left, right, a, b, maximum, scale, reciprocal, inv;
    Duplicate(one, 1.0f, full);
    for (uint16_t r = 0; r < rows; ++r) {
        LoadHalfRow(left, a, input + r * DIM, full);
        LoadHalfRow(right, b, input + r * DIM + 64, full);
        Max(a, a, b, full);
        Reduce<AscendC::Reg::ReduceType::MAX>(maximum, a, full);
        Muls(scale, maximum, 1.0f / 448.0f, lane);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(scales + r * SCALE_STRIDE, scale, lane);
        Div<float, &DIV_MODE>(reciprocal, one, scale, lane);
        Duplicate(inv, reciprocal, full);
        SaveHalfRow(k + r * DIM, left, inv, full);
        SaveHalfRow(k + r * DIM + 64, right, inv, full);
    }
}
}  // namespace vec

template <HardEvent E>
__aicore__ inline void SyncPipe()
{
    SetFlag<E>(EVENT_ID0);
    WaitFlag<E>(EVENT_ID0);
}

__aicore__ inline int64_t KeyOffset(uint32_t slot)
{
    return static_cast<int64_t>(slot / PAGE) * PAGE_BYTES + (slot % PAGE) * DIM;
}

__aicore__ inline int64_t ScaleOffset(uint32_t slot)
{
    return static_cast<int64_t>(slot / PAGE) * (PAGE_BYTES / sizeof(float)) +
           PAGE * DIM / sizeof(float) + slot % PAGE;
}

__aicore__ inline bool CheckGroup(const LocalTensor<int32_t>& slots, uint32_t row, uint32_t start)
{
    // The caller verifies that the expected slots are within one page.
    // Ascend 950 stores the first int32 of each aligned pair in the low half.
    const auto pairs = slots.ReinterpretCast<uint64_t>();
    const uint32_t i = row / 2;
    constexpr uint64_t step = (1ULL << 32) | 1;
    const uint64_t first = (static_cast<uint64_t>(start + 1) << 32) | start;
    if (pairs.GetValue(i) != first) return false;
    uint64_t mismatch = 0;
    for (uint32_t j = 1; j < GROUP / 2; ++j) {
        mismatch |= pairs.GetValue(i + j) ^ (first + (2 * j) * step);
    }
    return mismatch == 0;
}

// For UB -> GM the source advances in 32-byte units and the destination
// advances by the exact block length. Zero gaps pack n FP32s into 4*n bytes.
__aicore__ inline void WriteScales(const GlobalTensor<float>& dst, const LocalTensor<float>& src,
                                  uint32_t slot, uint32_t row, uint32_t n)
{
    DataCopyPad(dst[ScaleOffset(slot)], src[row * SCALE_STRIDE],
                DataCopyExtParams{static_cast<uint16_t>(n), sizeof(float), 0, 0, 0});
}

// Policy 0 = per-row writes, 1 = group only scales, 2 = group both K and scales.
__aicore__ inline void IndexerQuantCacheFp8(GM_ADDR input, GM_ADDR mapping, GM_ADDR packed,
                                                uint32_t size, uint32_t pages, uint32_t tile, uint32_t policy)
{
    TPipe pipe;
    TBuf<TPosition::VECCALC> storage;
    constexpr uint32_t INPUT = TILE * DIM * sizeof(bfloat16_t);
    constexpr uint32_t KEY = TILE * DIM;
    constexpr uint32_t SCALE = TILE * SCALE_STRIDE * sizeof(float);
    constexpr uint32_t INDEX = TILE * sizeof(int32_t);
    pipe.InitBuffer(storage, INPUT + KEY + INDEX + SCALE);
    auto ub = storage.Get<uint8_t>();
    auto x = ub.ReinterpretCast<bfloat16_t>();
    auto k = ub[INPUT].ReinterpretCast<fp8_e4m3fn_t>();
    auto scales = ub[INPUT + KEY].ReinterpretCast<float>();
    auto slots = ub[INPUT + KEY + SCALE].ReinterpretCast<int32_t>();
    GlobalTensor<bfloat16_t> xGm;
    GlobalTensor<int32_t> mapGm;
    GlobalTensor<fp8_e4m3fn_t> kGm;
    GlobalTensor<float> scaleGm;
    xGm.SetGlobalBuffer((__gm__ bfloat16_t*)input);
    mapGm.SetGlobalBuffer((__gm__ int32_t*)mapping);
    kGm.SetGlobalBuffer((__gm__ fp8_e4m3fn_t*)packed);
    scaleGm.SetGlobalBuffer((__gm__ float*)packed);
    const auto original = GetCtrlSpr<60, 60>();
    SetCtrlSpr<60, 60>(0);
    const uint32_t stride = GetBlockNum() * tile;
    for (uint32_t base = GetBlockIdx() * tile; base < size; base += stride) {
        uint32_t count = (size - base < tile) ? size - base : tile;
        DataCopyPad(slots, mapGm[base], DataCopyExtParams{1, count * 4, 0, 0, 0},
                    DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        DataCopy(x, xGm[static_cast<int64_t>(base) * DIM], count * DIM);
        SyncPipe<HardEvent::MTE2_S>();
        SyncPipe<HardEvent::MTE2_V>();
        vec::Quantize((__ubuf__ bfloat16_t*)x.GetPhyAddr(), (__ubuf__ fp8_e4m3fn_t*)k.GetPhyAddr(),
                      (__ubuf__ float*)scales.GetPhyAddr(), count);
        SyncPipe<HardEvent::V_MTE3>();
        for (uint32_t r = 0; r < count; r += GROUP) {
            uint32_t start = static_cast<uint32_t>(slots.GetValue(r));
            const bool merge = policy != 0 && r + GROUP <= count && start / PAGE < pages &&
                               start % PAGE <= PAGE - GROUP && CheckGroup(slots, r, start);
            if (merge && policy == 2) {
                DataCopy(kGm[KeyOffset(start)], k[r * DIM], GROUP * DIM);
                WriteScales(scaleGm, scales, start, r, GROUP);
                continue;
            }
            for (uint32_t j = r; j < r + GROUP && j < count; ++j) {
                const uint32_t slot = static_cast<uint32_t>(slots.GetValue(j));
                if (slot / PAGE >= pages) continue;  // includes -1 padding
                DataCopy(kGm[KeyOffset(slot)], k[j * DIM], DIM);
                if (!merge) WriteScales(scaleGm, scales, slot, j, 1);
            }
            if (merge) WriteScales(scaleGm, scales, start, r, GROUP);
        }
        if (size - base > stride) {
            PipeBarrier<PIPE_ALL>();
        }
    }
    SetCtrlSpr<60, 60>(original);
}
}  // namespace iq8
