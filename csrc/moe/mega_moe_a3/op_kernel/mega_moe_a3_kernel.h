/**
 * Copyright (c) 2026. Licensed under the Apache License, Version 2.0.
 *
 * \file mega_moe_a3_kernel.h
 * \brief Decode-optimized fused MoE kernel for Atlas A3 (arch 2201), W8A8 int8.
 *
 * One MIX_AIC_1_2 launch performs dispatch, GMM1, activation, GMM2 and combine:
 *
 *   Vector cores (2 per cube core)            Cube cores
 *   ----------------------------------------  ------------------------------------------
 *   count local (token, k) pairs per expert
 *   all-to-all counts, epoch-tagged flags
 *   signal FLAG_COUNTS ---------------------> read counts, plan units, warm L2
 *   quantize x rows, push each (token, k)
 *   row to its final slot on the owner rank
 *   signal FLAG_A_READY --------------------> GMM1 tiles of batch b
 *   wait FLAG_GMM1_DONE <------------------- signal FLAG_GMM1_DONE
 *   dequant + SwiGLU -> bf16, quantize rows
   to int8
 *   signal FLAG_A2_READY -------------------> GMM2 tiles of batch b
 *   wait FLAG_GMM2_DONE <------------------- signal FLAG_GMM2_DONE
 *   dequant GMM2 -> bf16, push rows to the
 *   ranks that own the tokens
 *   wait for incoming rows, weighted sum -> y
 *
 * What removes the fixed cost of the stock kernel:
 *   - each (token, k) row is pushed once, straight to its expert-major slot on
 *     the owner rank; there is no per-expert pull loop and no per-expert SyncAll
 *   - every 256-column weight block is one Matmul call, so all cube cores
 *     stream weights and no per-expert PipeBarrier<PIPE_ALL> is needed
 *   - the only cross-rank waits are the counts exchange and the final combine
 *
 * Synchronization rules:
 *   - CrossCoreSetFlag / CrossCoreWaitFlag<0x2> with flag ids 0..4; 11..14 are
 *     used by SyncAll
 *   - SyncAll<true> is the vector-only barrier; the cube side never calls SyncAll
 *   - GM flag stores are followed by DataCacheCleanAndInvalid, flag reads are
 *     preceded by it
 *   - every cross-call flag carries the call epoch, so a flag left over from the
 *     previous call never satisfies a wait
 */

#ifndef SGL_MEGA_MOE_A3_KERNEL_H
#define SGL_MEGA_MOE_A3_KERNEL_H

#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "mega_moe_a3_tiling_data.h"
#include "mega_moe_a3_layout.h"

namespace mega_moe_a3 {
using namespace AscendC;
using optiling::MegaMoeA3TilingData;

constexpr uint16_t FLAG_COUNTS = 0;     // AIV -> AIC: counts table is in the workspace
constexpr uint16_t FLAG_A_READY = 1;    // AIV -> AIC: every dispatched row has arrived
constexpr uint16_t FLAG_GMM1_DONE = 2;  // AIC -> AIV
constexpr uint16_t FLAG_A2_READY = 3;   // AIV -> AIC
constexpr uint16_t FLAG_GMM2_DONE = 4;  // AIC -> AIV

constexpr int32_t TIME_AIV_ENTRY = 0;
constexpr int32_t TIME_AIV_COUNTS = 1;
constexpr int32_t TIME_AIV_ROWS = 2;
constexpr int32_t TIME_AIV_GMM1 = 3;
constexpr int32_t TIME_AIV_A2 = 4;
constexpr int32_t TIME_AIV_GMM2 = 5;
constexpr int32_t TIME_AIV_PUSHED = 6;
constexpr int32_t TIME_AIV_DREADY = 7;
constexpr int32_t TIME_AIV_DONE = 8;
constexpr int32_t TIME_AIC_ENTRY = 9;
constexpr int32_t TIME_AIC_COUNTS = 10;
constexpr int32_t TIME_AIC_ROWS = 11;
constexpr int32_t TIME_AIC_GMM1 = 12;
constexpr int32_t TIME_AIC_A2 = 13;
constexpr int32_t TIME_AIC_GMM2 = 14;

constexpr int32_t TIME_STRIDE = 128;  // int64 slots per phase row of wsTime

// Diagnostics driven by the optional time_out tensor. Row TIME_PROBE of that
// tensor holds one value per core: column aivIdx_ for a vector core, column
// 64 + cubeIdx_ for a cube core. 1..15 is the last stage the core reached;
// values >= kProbeStuckBase mean a WaitFlags call gave up at
// kProbeStuckBase + group * 256 + slot * 16 + stage.
constexpr int32_t TIME_PROBE = 15;
constexpr int64_t kProbeStuckBase = 1000;
constexpr int64_t kProbeSpinLimit = 1 << 17;  // ~16 ms of Dcci + load per slot

// Cross-call flags are 64-bit tags derived from the call epoch. A tag matches
// neither a stale flag of an earlier call nor leftover HCCL buffer content.
constexpr uint64_t kFlagMult = 0x9E3779B97F4A7C15ULL;
constexpr uint64_t kFlagSalt = 0x5A5A5A5A5A5A5A5AULL;

// int8 ND activations x int8 fractal-NZ weights -> int32 accumulators.
// Matmul configuration: one 256-column weight block per call, M up to 128.
__aicore__ constexpr MatmulConfig GetMmConfig()
{
    MatmulConfig cfg = GetMDLConfig(false, false, 0, true, false, false, true);
    cfg.singleCoreM = kTileM;
    cfg.singleCoreN = kTileN;
    cfg.singleCoreK = 4096;
    cfg.basicM = kTileM;
    cfg.basicN = kTileN;
    cfg.basicK = 128;
    return cfg;
}

__aicore__ constexpr MatmulApiStaticTiling GetMmStaticTiling(MatmulApiStaticTiling t)
{
    t.stepM = 1;
    t.stepN = 1;
    t.stepKa = 4;
    t.stepKb = 4;
    t.depthA1 = 8;
    t.depthB1 = 8;
    t.isBias = false;
    return t;
}

struct MmTypes {
    using AT = MatmulType<TPosition::GM, CubeFormat::ND, int8_t, false>;
    using BT = MatmulType<TPosition::GM, CubeFormat::NZ, int8_t, false>;
    using CT = MatmulType<TPosition::GM, CubeFormat::ND, int32_t, false>;
    using BiasT = MatmulType<TPosition::GM, CubeFormat::ND, int32_t, false>;

    static constexpr MatmulConfig kConfig = GetMmConfig();
    static constexpr MatmulApiStaticTiling kTiling = GetMmStaticTiling(GetMatmulApiTiling<AT, BT, CT, BiasT>(kConfig));
    using MatmulObj = matmul::MatmulImpl<AT, BT, CT, BiasT, kTiling>;
};

__aicore__ inline void Dcci(__gm__ void *addr)
{
    GlobalTensor<uint8_t> t;
    t.SetGlobalBuffer(reinterpret_cast<GM_ADDR>(addr));
    // The asm statements stop the compiler from discarding the cache maintenance.
    __asm__ __volatile__("");
    DataCacheCleanAndInvalid<uint8_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(t);
    __asm__ __volatile__("");
}

__aicore__ inline int64_t LoadI64(__gm__ int64_t *addr)
{
    Dcci(addr);
    return *addr;
}

__aicore__ inline void StoreI64(__gm__ int64_t *addr, int64_t value)
{
    *addr = value;
    Dcci(addr);
}

__aicore__ inline int64_t EpochTag(int32_t epoch)
{
    return static_cast<int64_t>((kFlagMult * static_cast<uint64_t>(epoch)) ^ kFlagSalt);
}

// Address of element `index` of a TensorList input (a device array of pointers).
template <typename T>
__aicore__ inline __gm__ T *TensorAddr(uint32_t index, GM_ADDR list)
{
    __gm__ uint64_t *base = reinterpret_cast<__gm__ uint64_t *>(list);
    uint64_t offset = *base;
    return reinterpret_cast<__gm__ T *>(*(base + (offset >> 3) + index));
}

template <HardEvent ev>
__aicore__ inline void PipeSync()
{
    SetFlag<ev>(EVENT_ID0);
    WaitFlag<ev>(EVENT_ID0);
}

__aicore__ inline void GmToUb(const LocalTensor<uint8_t> &dst, GM_ADDR src, uint32_t bytes)
{
    GlobalTensor<uint8_t> g;
    g.SetGlobalBuffer(src);
    DataCopyPad(dst, g, DataCopyExtParams{1, bytes, 0, 0, 0}, DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
}

// `blocks` blocks of `blockBytes` bytes, `gapBytes` of GM between consecutive blocks.
__aicore__ inline void GmToUb2D(const LocalTensor<uint8_t> &dst, GM_ADDR src, uint16_t blocks, uint32_t blockBytes,
                                uint32_t gapBytes)
{
    GlobalTensor<uint8_t> g;
    g.SetGlobalBuffer(src);
    DataCopyPad(dst, g, DataCopyExtParams{blocks, blockBytes, gapBytes / 32, 0, 0},
                DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
}

__aicore__ inline void UbToGm(GM_ADDR dst, const LocalTensor<uint8_t> &src, uint32_t bytes)
{
    GlobalTensor<uint8_t> g;
    g.SetGlobalBuffer(dst);
    DataCopyPad(g, src, DataCopyExtParams{1, bytes, 0, 0, 0});
}

// `blocks` blocks of `blockBytes` bytes from UB, `gapBytes` of GM between consecutive blocks.
__aicore__ inline void UbToGm2D(GM_ADDR dst, const LocalTensor<uint8_t> &src, uint16_t blocks, uint32_t blockBytes,
                                uint32_t gapBytes)
{
    GlobalTensor<uint8_t> g;
    g.SetGlobalBuffer(dst);
    DataCopyPad(g, src, DataCopyExtParams{blocks, blockBytes, 0, gapBytes / 32, 0});
}

__aicore__ inline int32_t Min32(int32_t a, int32_t b)
{
    return a < b ? a : b;
}

// Column offset (elements) of a 256-column block inside a fractal-NZ [K, N] int8 matrix.
__aicore__ inline int64_t NzColOffset(int32_t block, int32_t k)
{
    return static_cast<int64_t>(block) * kTileN * ((k + 15) / 16 * 16);
}

class MegaMoeA3
{
public:
    __aicore__ inline MegaMoeA3(GM_ADDR context, GM_ADDR x, GM_ADDR topkIds, GM_ADDR topkWeights, GM_ADDR weight1,
                                GM_ADDR weight2, GM_ADDR scale1, GM_ADDR scale2, GM_ADDR xActiveMask, GM_ADDR epoch,
                                GM_ADDR timeOut, GM_ADDR y, GM_ADDR tokenNums, GM_ADDR userWs, MegaMoeA3TilingData *td,
                                TPipe *pipe)
        : td_(td),
          pipe_(pipe),
          ctx_(reinterpret_cast<const __gm__ uint64_t *>(context)),
          x_(x),
          topkIds_(topkIds),
          topkWeights_(topkWeights),
          weight1_(weight1),
          weight2_(weight2),
          scale1_(scale1),
          scale2_(scale2),
          xActiveMask_(xActiveMask),
          epochTensor_(epoch),
          timeOut_(timeOut),
          y_(y),
          tokenNums_(tokenNums)
    {
        cap_ = td->cap;
        h_ = td->hidden;
        i_ = td->inter;
        k_ = td->topk;
        e_ = td->localExperts;
        p_ = td->epSize;
        eg_ = td->numExperts;
        hasMask_ = td->hasMask;
        activation_ = td->activation;
        clamp_ = td->clamp;
        alpha_ = td->alpha;
        beta_ = td->beta;
        rowBatch_ = td->rowBatch;
        timing_ = td->timing;
        // 0: production, 1: stamps and bounded waits, 10 + N: also stop after stage N.
        probe_ = timing_ >= 10 ? timing_ - 10 : 0;
        prefetch_ = td->reserved0;
        offA_ = td->offA;
        offScaleA_ = td->offScaleA;
        offMetaA_ = td->offMetaA;
        offD_ = td->offD;
        offCounts_ = td->offCounts;
        offFlags_ = td->offFlags;
        wsPart_ = userWs + td->wsPart;
        wsCounts_ = userWs + td->wsCounts;
        wsEpoch_ = userWs + td->wsEpoch;
        wsTime_ = userWs + td->wsTime;
        c1_ = userWs + td->wsC1;
        act_ = userWs + td->wsAct;
        a2_ = userWs + td->wsA2;
        s2_ = userWs + td->wsS2;
        c2_ = userWs + td->wsC2;
        yWs_ = userWs + td->wsY;

        cubeIdx_ = static_cast<int32_t>(GetBlockIdx());
        cubeNum_ = static_cast<int32_t>(GetBlockNum());
        // GetBlockIdx() is already the global AIV index on the vector side of a
        // MIX_AIC_1_2 launch: the two AIVs sharing cube core i report 2*i and
        // 2*i+1, and GetSubBlockIdx() is GetBlockIdx() % 2. Adding it to the
        // cube index again skips half the indices (1, 3, ... never occur) and
        // duplicates the rest, which breaks every aivIdx_-strided row loop and
        // leaves the SetFlag(aivIdx_) / WaitFlags(group, P) handshake with fewer
        // than P writers, so the wait never completes.
        aivIdx_ = static_cast<int32_t>(GetBlockIdx());
        aivNum_ = 2 * cubeNum_;

        // Rows handled by one activation / dequantization pass: the float tile of
        // one operand must fit in a row buffer (h_ * 4 bytes).
        rbRows_ = Min32(16, h_ / kTileN);
        if (rbRows_ < 1) {
            rbRows_ = 1;
        }
        // Same upper bound as mega_moe_a3::MaxUnits; that helper is host-only
        // and cannot be called from an aicore constructor.
        maxUnits_ = static_cast<int32_t>(e_ + (static_cast<int64_t>(cap_) * p_ * k_ + kTileM - 1) / kTileM);
    }

    __aicore__ inline void ProcessAiv();
    __aicore__ inline void ProcessAic();

private:
    // ------------------------------------------------------------------ UB layout
    __aicore__ inline int64_t Align(int64_t v) const
    {
        return (v + 511) / 512 * 512;
    }

    template <typename T>
    __aicore__ inline LocalTensor<T> At(int64_t byteOffset)
    {
        return ub_[static_cast<uint32_t>(byteOffset)].template ReinterpretCast<T>();
    }

    // Same field order on both core types; the cube side stops after oBatch_.
    __aicore__ inline void InitUbLayout(bool vectorSide)
    {
        int64_t off = 0;
        oWin_ = off;
        off += Align(64 * 8);
        oCnt_ = off;
        off += Align(static_cast<int64_t>(eg_) * 4);
        oSeq_ = off;
        off += Align(static_cast<int64_t>(eg_) * 4);
        oFull_ = off;
        off += Align(static_cast<int64_t>(p_) * eg_ * 4);
        oCol_ = off;
        off += Align(static_cast<int64_t>(eg_) * 4);
        oMeta_ = off;
        off += Align(static_cast<int64_t>(e_) * 4) * 2;
        oUnits_ = off;
        off += Align(static_cast<int64_t>(maxUnits_) * 16);
        oBatch_ = off;
        off += Align(static_cast<int64_t>(maxUnits_) * 4);
        oUnitRow_ = off;
        off += Align(static_cast<int64_t>(maxUnits_) * 4);
        if (!vectorSide) {
            ubBytes_ = off;
            return;
        }
        // DataCopyPad UB->GM requires the UB source to be 32-byte aligned. The
        // per-source local-expert count slice is not, so stage it here.
        oSlice_ = off;
        off += Align(static_cast<int64_t>(e_) * 4);
        oIds_ = off;
        off += Align(static_cast<int64_t>(64 * k_) * 4);
        oMisc_ = off;
        off += 4096;
        oXb_ = off;
        off += Align(static_cast<int64_t>(h_) * 2);
        oXf_ = off;
        off += Align(static_cast<int64_t>(h_) * 4);
        oXa_ = off;
        off += Align(static_cast<int64_t>(h_) * 4);
        oXt_ = off;
        off += Align(static_cast<int64_t>(h_) * 4);
        oXi_ = off;
        off += Align(static_cast<int64_t>(h_) * 4);
        oXh_ = off;
        off += Align(static_cast<int64_t>(h_) * 2);
        oXq_ = off;
        off += Align(static_cast<int64_t>(h_));
        ubBytes_ = off;
    }

    __aicore__ inline GM_ADDR Win(int32_t rank)
    {
        return reinterpret_cast<GM_ADDR>(At<int64_t>(oWin_).GetValue(rank));
    }

    __aicore__ inline void LoadWindowTable()
    {
        // Mc2MoeContext: {uint32 epRankId; uint32 rankSizePerServer; uint64 kfcContextAddr; uint64 epHcclBuffer_[...]}
        me_ = static_cast<int32_t>(*ctx_ & 0xffffffffu);
        LocalTensor<int64_t> win = At<int64_t>(oWin_);
        for (int32_t r = 0; r < p_; ++r) {
            win.SetValue(r, static_cast<int64_t>(ctx_[2 + r]));
        }
    }

    __aicore__ inline bool TokenActive(int32_t token) const
    {
        if (hasMask_ == 0) {
            return true;
        }
        return reinterpret_cast<const __gm__ int8_t *>(xActiveMask_)[token] != 0;
    }

    __aicore__ inline float RouteWeight(int32_t token, int32_t kk) const
    {
        return reinterpret_cast<const __gm__ float *>(topkWeights_)[static_cast<int64_t>(token) * k_ + kk];
    }

    __aicore__ inline void MarkTime(int32_t slot, int32_t core)
    {
        if (timing_ != 0) {
            // Stamps go to the caller's tensor when it supplied one, else to the workspace.
            GM_ADDR base = timeOut_ != nullptr ? timeOut_ : wsTime_;
            *(reinterpret_cast<__gm__ int64_t *>(base) + slot * TIME_STRIDE + core) =
                static_cast<int64_t>(GetSystemCycle());
        }
    }

    // Column of this core in the TIME_PROBE row of time_out.
    __aicore__ inline int32_t ProbeColumn() const
    {
        if ASCEND_IS_AIV {
            return aivIdx_;
        }
        return 64 + cubeIdx_;
    }

    // Writes this core's last reached stage. Only active when the caller asked for
    // stamps; a plain call (time_out absent) pays one pointer test per stage.
    __aicore__ inline void MarkStage(int32_t stage)
    {
        stage_ = stage;
        if (timeOut_ == nullptr) {
            return;
        }
        *(reinterpret_cast<__gm__ int64_t *>(timeOut_) + TIME_PROBE * TIME_STRIDE + ProbeColumn()) =
            static_cast<int64_t>(stage);
    }

    // Records a WaitFlags slot that stayed without this call's tag for
    // kProbeSpinLimit polls: group 0..2 (counts, rows arrived, outputs pushed),
    // slot is the source rank, stage_ the stage the core had reached.
    __aicore__ inline void RecordStuck(int64_t groupByteOffset, int32_t slot)
    {
        if (timeOut_ == nullptr) {
            return;
        }
        const int64_t group = groupByteOffset / kFlagStride;
        const int64_t value = kProbeStuckBase + group * 256 + static_cast<int64_t>(slot) * 16 + stage_;
        *(reinterpret_cast<__gm__ int64_t *>(timeOut_) + TIME_PROBE * TIME_STRIDE + ProbeColumn()) = value;
    }

    // Writes this call's tag into slot `rank` of a flag group of rank `rank`'s window.
    __aicore__ inline void SetFlag(int32_t rank, int64_t groupByteOffset)
    {
        StoreI64(reinterpret_cast<__gm__ int64_t *>(Win(rank) + offFlags_ + groupByteOffset) + me_, tag_);
    }

    // Spins until `count` flags of a local group carry this call's tag.
    __aicore__ inline void WaitFlags(int64_t groupByteOffset, int32_t count)
    {
        __gm__ int64_t *flags = reinterpret_cast<__gm__ int64_t *>(Win(me_) + offFlags_ + groupByteOffset);
        for (int32_t s = 0; s < count; ++s) {
            int64_t spins = 0;
            while (LoadI64(flags + s) != tag_) {
                // A caller that asked for stamps also asked for a bounded wait, so
                // a missing flag ends the call instead of the device.
                if (timeOut_ != nullptr && ++spins > kProbeSpinLimit) {
                    RecordStuck(groupByteOffset, s);
                    break;
                }
            }
        }
    }

    // Builds the unit list (expert asc, M-tile asc) from the per-expert row counts.
    __aicore__ inline int32_t BuildUnits(const LocalTensor<int32_t> &m, const LocalTensor<int32_t> &rowBase,
                                         const LocalTensor<int32_t> &units)
    {
        int32_t n = 0;
        for (int32_t e = 0; e < e_; ++e) {
            const int32_t rows = m.GetValue(e);
            for (int32_t off = 0; off < rows; off += kTileM) {
                units.SetValue(n * 4, e);
                units.SetValue(n * 4 + 1, off / kTileM);
                units.SetValue(n * 4 + 2, Min32(kTileM, rows - off));
                units.SetValue(n * 4 + 3, rowBase.GetValue(e) + off);
                ++n;
            }
        }
        return n;
    }

    // Batches are maximal runs of whole units whose row sum fits rowBatch_.
    __aicore__ inline int32_t BuildBatches(const LocalTensor<int32_t> &units, int32_t nUnits,
                                           const LocalTensor<int32_t> &batchEnd)
    {
        int32_t n = 0;
        int32_t acc = 0;
        for (int32_t u = 0; u < nUnits; ++u) {
            const int32_t rows = units.GetValue(u * 4 + 2);
            if (acc > 0 && acc + rows > rowBatch_) {
                batchEnd.SetValue(n++, u);
                acc = 0;
            }
            acc += rows;
        }
        if (acc > 0) {
            batchEnd.SetValue(n++, nUnits);
        }
        return n;
    }

    // ---------------------------------------------------------------- vector phases
    __aicore__ inline void PhaseCountLocal();
    __aicore__ inline void PhaseExchangeCounts();
    __aicore__ inline float QuantizeRow(GM_ADDR src, int32_t count);
    __aicore__ inline void PhaseDispatch();
    __aicore__ inline void LoadScales(GM_ADDR src, const LocalTensor<float> &dst);
    __aicore__ inline void Silu(const LocalTensor<float> &out, const LocalTensor<float> &gate, int32_t count);
    __aicore__ inline void TanhExp(const LocalTensor<float> &out, const LocalTensor<float> &src,
                                   const LocalTensor<float> &tmp, int32_t count);
    __aicore__ inline void Activate(const LocalTensor<float> &out, const LocalTensor<float> &gate,
                                    const LocalTensor<float> &up, int32_t count);
    __aicore__ inline void FillUnitRows(int32_t uBegin, int32_t uEnd, int32_t *rowsOut);
    __aicore__ inline void EpilogueAct(int32_t uBegin, int32_t uEnd);
    __aicore__ inline void QuantizeActRows(int32_t rows);
    __aicore__ inline void EpilogueDequant(int32_t uBegin, int32_t uEnd);
    __aicore__ inline void PushRows(int32_t rowLo, int32_t rowHi);
    __aicore__ inline void PhaseCombine();

    // ------------------------------------------------------------------ cube phases
    __aicore__ inline void RunGmm1(int32_t expert, int32_t rows, int32_t srcRow, int32_t block, int32_t unitRow);
    __aicore__ inline void RunGmm2(int32_t expert, int32_t rows, int32_t block, int32_t unitRow);
    __aicore__ inline void PrefetchWeights(const LocalTensor<int32_t> &units, int32_t uEnd);

    MegaMoeA3TilingData *td_;
    TPipe *pipe_;
    MmTypes::MatmulObj mm_;
    GlobalTensor<int8_t> aGm_;
    GlobalTensor<int8_t> bGm_;
    GlobalTensor<int32_t> c1Gm_;
    GlobalTensor<int32_t> c2Gm_;

    // inputs
    const __gm__ uint64_t *ctx_;
    GM_ADDR x_;
    GM_ADDR topkIds_;
    GM_ADDR topkWeights_;
    GM_ADDR weight1_;
    GM_ADDR weight2_;
    GM_ADDR scale1_;
    GM_ADDR scale2_;
    GM_ADDR xActiveMask_;
    GM_ADDR epochTensor_;
    GM_ADDR timeOut_;
    GM_ADDR y_;
    GM_ADDR tokenNums_;

    // geometry
    int32_t cap_ = 0;
    int32_t h_ = 0;
    int32_t i_ = 0;
    int32_t k_ = 0;
    int32_t e_ = 0;
    int32_t p_ = 0;
    int32_t eg_ = 0;
    int32_t hasMask_ = 0;
    int32_t activation_ = 0;
    float clamp_ = 0.0f;
    float alpha_ = 0.0f;
    float beta_ = 0.0f;
    int32_t rowBatch_ = 0;
    int32_t timing_ = 0;
    int32_t probe_ = 0;
    int32_t stage_ = 0;
    int32_t prefetch_ = 0;
    int32_t rbRows_ = 16;
    int32_t maxUnits_ = 0;

    // window / workspace
    int64_t offA_ = 0;
    int64_t offScaleA_ = 0;
    int64_t offMetaA_ = 0;
    int64_t offD_ = 0;
    int64_t offCounts_ = 0;
    int64_t offFlags_ = 0;
    GM_ADDR wsPart_ = nullptr;
    GM_ADDR wsCounts_ = nullptr;
    GM_ADDR wsEpoch_ = nullptr;
    GM_ADDR wsTime_ = nullptr;
    GM_ADDR c1_ = nullptr;
    GM_ADDR act_ = nullptr;
    GM_ADDR a2_ = nullptr;
    GM_ADDR s2_ = nullptr;
    GM_ADDR c2_ = nullptr;
    GM_ADDR yWs_ = nullptr;

    // core identity and call state
    int32_t cubeIdx_ = 0;
    int32_t cubeNum_ = 0;
    int32_t aivIdx_ = 0;
    int32_t aivNum_ = 0;
    int32_t me_ = 0;
    int32_t epoch_ = 0;
    int64_t tag_ = 0;
    int32_t totalRows_ = 0;

    // UB layout
    TBuf<TPosition::VECCALC> ubBuf_;
    LocalTensor<uint8_t> ub_;
    int64_t ubBytes_ = 0;
    int64_t oWin_ = 0;
    int64_t oCnt_ = 0;
    int64_t oSeq_ = 0;
    int64_t oFull_ = 0;
    int64_t oCol_ = 0;
    int64_t oMeta_ = 0;
    int64_t oUnits_ = 0;
    int64_t oBatch_ = 0;
    int64_t oUnitRow_ = 0;
    int64_t oSlice_ = 0;
    int64_t oIds_ = 0;
    int64_t oMisc_ = 0;
    int64_t oXb_ = 0;
    int64_t oXf_ = 0;
    int64_t oXa_ = 0;
    int64_t oXt_ = 0;
    int64_t oXi_ = 0;
    int64_t oXh_ = 0;
    int64_t oXq_ = 0;
};

// ======================================================================= vector side

// oCnt_ = number of this rank's active (token, k) pairs per global expert.
__aicore__ inline void MegaMoeA3::PhaseCountLocal()
{
    LocalTensor<int32_t> cnt = At<int32_t>(oCnt_);
    Duplicate(cnt, static_cast<int32_t>(0), eg_);
    PipeSync<HardEvent::V_S>();
    LocalTensor<int32_t> ids = At<int32_t>(oIds_);
    const uint32_t rowBytes = static_cast<uint32_t>(k_) * 4U;
    for (int32_t t = aivIdx_; t < cap_; t += aivNum_) {
        if (!TokenActive(t)) {
            continue;
        }
        const int64_t off = static_cast<int64_t>(t) * k_ * 4;
        GmToUb(ids.ReinterpretCast<uint8_t>(), topkIds_ + off, rowBytes);
        PipeSync<HardEvent::MTE2_S>();
        for (int32_t kk = 0; kk < k_; ++kk) {
            const int32_t g = ids.GetValue(kk);
            // The provider counts every mask-active pair with a valid id, including a
            // pair whose routing weight is 0; expert_token_nums must agree with it.
            if (g >= 0 && g < eg_) {
                cnt.SetValue(g, cnt.GetValue(g) + 1);
            }
        }
    }
    PipeSync<HardEvent::S_MTE3>();
    UbToGm(wsPart_ + static_cast<int64_t>(aivIdx_) * eg_ * 4, cnt.ReinterpretCast<uint8_t>(),
           static_cast<uint32_t>(eg_) * 4U);
    PipeSync<HardEvent::MTE3_S>();
}

// Core 0 reduces the partial counts and publishes them to every rank. All
// cores then load the full [source rank][global expert] table and derive the
// row layout of the local experts.
__aicore__ inline void MegaMoeA3::PhaseExchangeCounts()
{
    LocalTensor<int32_t> cnt = At<int32_t>(oCnt_);
    if (aivIdx_ == 0) {
        // Scratch (oXb_ .. oXt_) holds aivNum_ * chunk partial counts.
        int32_t chunk = static_cast<int32_t>((oXt_ - oXb_) / (static_cast<int64_t>(aivNum_) * 4));
        chunk = chunk / 8 * 8;
        if (chunk < 8) {
            chunk = 8;
        }
        LocalTensor<int32_t> rows = At<int32_t>(oXb_);
        for (int32_t c0 = 0; c0 < eg_; c0 += chunk) {
            const int32_t n = Min32(chunk, eg_ - c0);
            GmToUb2D(rows.ReinterpretCast<uint8_t>(), wsPart_ + static_cast<int64_t>(c0) * 4,
                     static_cast<uint16_t>(aivNum_), static_cast<uint32_t>(n) * 4U,
                     static_cast<uint32_t>(eg_ - n) * 4U);
            PipeSync<HardEvent::MTE2_V>();
            for (int32_t r = 1; r < aivNum_; ++r) {
                Add(rows, rows, rows[r * n], n);
                PipeBarrier<PIPE_V>();
            }
            Adds(cnt[c0], rows, static_cast<int32_t>(0), n);
            PipeBarrier<PIPE_V>();
        }
        PipeSync<HardEvent::V_MTE3>();
        // The flag follows the completed copy on every destination.
        for (int32_t d = 0; d < p_; ++d) {
            UbToGm(Win(d) + offCounts_ + static_cast<int64_t>(me_) * eg_ * 4, cnt.ReinterpretCast<uint8_t>(),
                   static_cast<uint32_t>(eg_) * 4U);
            PipeSync<HardEvent::MTE3_S>();
            SetFlag(d, 0);
        }
    }
    WaitFlags(0, p_);

    LocalTensor<int32_t> full = At<int32_t>(oFull_);
    GmToUb(full.ReinterpretCast<uint8_t>(), Win(me_) + offCounts_, static_cast<uint32_t>(p_) * eg_ * 4U);
    PipeSync<HardEvent::MTE2_S>();

    // Column sums over the source ranks use vector adds; the prefix sum over
    // experts is a single scalar pass. oCol_ then holds the inclusive prefix, so
    // the first window row of global expert g on its owner rank is
    // colPre(g) = (g == 0 ? 0 : oCol_[g - 1]).
    LocalTensor<int32_t> col = At<int32_t>(oCol_);
    Add(col, full, full[eg_], eg_);
    PipeBarrier<PIPE_V>();
    for (int32_t s = 2; s < p_; ++s) {
        Add(col, col, full[s * eg_], eg_);
        PipeBarrier<PIPE_V>();
    }
    PipeSync<HardEvent::V_S>();
    LocalTensor<int32_t> m = At<int32_t>(oMeta_);
    LocalTensor<int32_t> rowBase = At<int32_t>(oMeta_ + Align(static_cast<int64_t>(e_) * 4));
    int32_t base = 0;
    int32_t inclusive = 0;
    for (int32_t g = 0; g < eg_; ++g) {
        const int32_t colSum = col.GetValue(g);
        const int32_t e = g - me_ * e_;
        if (e >= 0 && e < e_) {
            m.SetValue(e, colSum);
            rowBase.SetValue(e, base);
            base += colSum;
        }
        inclusive += colSum;
        col.SetValue(g, inclusive);
    }
    totalRows_ = base;

    if (aivIdx_ == 0) {
        // The cube cores read the local-expert slice from the workspace.
        // The source slice starts at me_ * e_ elements, which is not 32-byte
        // aligned, so copy it into the aligned staging buffer first.
        LocalTensor<int32_t> slice = At<int32_t>(oSlice_);
        for (int32_t s = 0; s < p_; ++s) {
            for (int32_t e = 0; e < e_; ++e) {
                slice.SetValue(e, full.GetValue(s * eg_ + me_ * e_ + e));
            }
            PipeSync<HardEvent::S_MTE3>();
            UbToGm(wsCounts_ + static_cast<int64_t>(s) * e_ * 4, slice.ReinterpretCast<uint8_t>(),
                   static_cast<uint32_t>(e_) * 4U);
        }
        UbToGm(tokenNums_, m.ReinterpretCast<uint8_t>(), static_cast<uint32_t>(e_) * 4U);
        PipeSync<HardEvent::MTE3_S>();
    }
    SyncAll<true>();
    MarkStage(4);
    if (probe_ == 2) {
        return;
    }
    CrossCoreSetFlag<0x2, PIPE_MTE3>(FLAG_COUNTS);
}

// Quantizes `count` bf16 values of one GM row to int8 in oXq_ with a per-token
// dynamic scale and returns the dequant scale max|row| / 127. The formula and
// the rounding chain are those of the stock kernel (127 / max, rint, truncate).
__aicore__ inline float MegaMoeA3::QuantizeRow(GM_ADDR src, int32_t count)
{
    LocalTensor<bfloat16_t> xb = At<bfloat16_t>(oXb_);
    LocalTensor<float> xf = At<float>(oXf_);
    LocalTensor<float> xa = At<float>(oXa_);
    LocalTensor<float> xt = At<float>(oXt_);
    LocalTensor<int32_t> xi = At<int32_t>(oXi_);
    LocalTensor<half> xh = At<half>(oXh_);
    LocalTensor<int8_t> xq = At<int8_t>(oXq_);
    GmToUb(xb.ReinterpretCast<uint8_t>(), src, static_cast<uint32_t>(count) * 2U);
    PipeSync<HardEvent::MTE2_V>();
    Cast(xf, xb, RoundMode::CAST_NONE, count);
    PipeBarrier<PIPE_V>();
    Abs(xa, xf, count);
    PipeBarrier<PIPE_V>();
    ReduceMax(xt, xa, xt, count);
    PipeBarrier<PIPE_V>();
    PipeSync<HardEvent::V_S>();
    const float maxAbs = xt.GetValue(0);
    const float inv = maxAbs > 0.0f ? 127.0f / maxAbs : 127.0f;
    Muls(xf, xf, inv, count);
    PipeBarrier<PIPE_V>();
    Cast(xi, xf, RoundMode::CAST_RINT, count);
    PipeBarrier<PIPE_V>();
    SetDeqScale(static_cast<half>(1.0f));
    Cast(xh, xi, RoundMode::CAST_ROUND, count);
    PipeBarrier<PIPE_V>();
    Cast(xq, xh, RoundMode::CAST_TRUNC, count);
    PipeBarrier<PIPE_V>();
    return 1.0f / inv;
}

// Every active (token, k) row is quantized once and pushed to
//   row = colPre[g] + (rows of g sent by lower ranks) + q
// on the rank that owns expert g, where q is the pair's index among this
// rank's pairs for g in (token asc, k asc) order.
__aicore__ inline void MegaMoeA3::PhaseDispatch()
{
    LocalTensor<int32_t> seq = At<int32_t>(oSeq_);
    LocalTensor<int32_t> col = At<int32_t>(oCol_);
    LocalTensor<int32_t> full = At<int32_t>(oFull_);
    LocalTensor<int32_t> ids = At<int32_t>(oIds_);
    LocalTensor<int32_t> pair = At<int32_t>(oMisc_ + 2560);
    LocalTensor<uint8_t> rowQ = At<uint8_t>(oXq_);
    Duplicate(seq, static_cast<int32_t>(0), eg_);
    PipeSync<HardEvent::V_S>();

    const int32_t tb = 64;
    for (int32_t t0 = 0; t0 < cap_; t0 += tb) {
        const int32_t n = Min32(tb, cap_ - t0);
        GmToUb(ids.ReinterpretCast<uint8_t>(), topkIds_ + static_cast<int64_t>(t0) * k_ * 4,
               static_cast<uint32_t>(n) * k_ * 4U);
        PipeSync<HardEvent::MTE2_S>();
        for (int32_t j = 0; j < n; ++j) {
            const int32_t t = t0 + j;
            if (!TokenActive(t)) {
                continue;
            }
            const bool mine = (t % aivNum_) == aivIdx_;
            bool quantized = false;
            float scale = 0.0f;
            for (int32_t kk = 0; kk < k_; ++kk) {
                const int32_t g = ids.GetValue(j * k_ + kk);
                if (g < 0 || g >= eg_) {
                    continue;
                }
                const int32_t q = seq.GetValue(g);
                seq.SetValue(g, q + 1);
                if (!mine) {
                    continue;
                }
                int32_t dstRow = q;
                if (g > 0) {
                    dstRow += col.GetValue(g - 1);
                }
                for (int32_t s = 0; s < me_; ++s) {
                    dstRow += full.GetValue(s * eg_ + g);
                }
                const int32_t dst = g / e_;
                if (RouteWeight(t, kk) == 0.0f) {
                    // Counted by the provider and by this kernel, but its contribution is
                    // exactly zero: publish an empty slot (meta = -1, scale = 0) so the
                    // receiver skips it and the row stays deterministic.
                    pair.SetValue(0, 0);
                    pair.SetValue(8, -1);
                    PipeSync<HardEvent::S_MTE3>();
                    UbToGm(Win(dst) + offScaleA_ + static_cast<int64_t>(dstRow) * 4, pair.ReinterpretCast<uint8_t>(),
                           4);
                    UbToGm(Win(dst) + offMetaA_ + static_cast<int64_t>(dstRow) * 4, pair[8].ReinterpretCast<uint8_t>(),
                           4);
                    PipeSync<HardEvent::MTE3_S>();
                    continue;
                }
                if (!quantized) {
                    scale = QuantizeRow(x_ + static_cast<int64_t>(t) * h_ * 2, h_);
                    quantized = true;
                }
                union {
                    float f;
                    int32_t i;
                } scaleBits;
                scaleBits.f = scale;
                pair.SetValue(0, scaleBits.i);
                // The pair index travels with the row and addresses the output slot.
                // Index 8 is a 32-byte offset: DataCopyPad needs a 32-byte-aligned
                // UB source, and pair[1] is only 4-byte aligned.
                pair.SetValue(8, t * k_ + kk);
                PipeSync<HardEvent::V_MTE3>();
                PipeSync<HardEvent::S_MTE3>();
                UbToGm(Win(dst) + offA_ + static_cast<int64_t>(dstRow) * h_, rowQ, static_cast<uint32_t>(h_));
                UbToGm(Win(dst) + offScaleA_ + static_cast<int64_t>(dstRow) * 4, pair.ReinterpretCast<uint8_t>(), 4);
                UbToGm(Win(dst) + offMetaA_ + static_cast<int64_t>(dstRow) * 4, pair[8].ReinterpretCast<uint8_t>(), 4);
                // oXq_ and pair are rewritten by the next pair of this token.
                PipeSync<HardEvent::MTE3_S>();
            }
        }
    }
    SyncAll<true>();
    if (aivIdx_ < p_) {
        SetFlag(aivIdx_, kFlagStride);
    }
    WaitFlags(kFlagStride, p_);
    MarkStage(6);
    if (probe_ == 3) {
        return;
    }
    CrossCoreSetFlag<0x2, PIPE_MTE3>(FLAG_A_READY);
}

// Loads kTileN fp32 per-channel scales of one weight column block.
__aicore__ inline void MegaMoeA3::LoadScales(GM_ADDR src, const LocalTensor<float> &dst)
{
    GmToUb(dst.ReinterpretCast<uint8_t>(), src, kTileN * 4U);
    PipeSync<HardEvent::MTE2_V>();
}

// out = silu(gate) = gate / (1 + exp(-gate))
__aicore__ inline void MegaMoeA3::Silu(const LocalTensor<float> &out, const LocalTensor<float> &gate, int32_t count)
{
    Muls(out, gate, -1.0f, count);
    PipeBarrier<PIPE_V>();
    Exp(out, out, count);
    PipeBarrier<PIPE_V>();
    Adds(out, out, 1.0f, count);
    PipeBarrier<PIPE_V>();
    Div(out, gate, out, count);
    PipeBarrier<PIPE_V>();
}

// out = tanh(src) = 1 - 2 / (exp(2 * src) + 1); saturates to +-1 at the extremes.
__aicore__ inline void MegaMoeA3::TanhExp(const LocalTensor<float> &out, const LocalTensor<float> &src,
                                          const LocalTensor<float> &tmp, int32_t count)
{
    Muls(tmp, src, 2.0f, count);
    PipeBarrier<PIPE_V>();
    Exp(tmp, tmp, count);
    PipeBarrier<PIPE_V>();
    Adds(tmp, tmp, 1.0f, count);
    PipeBarrier<PIPE_V>();
    Duplicate(out, 2.0f, count);
    PipeBarrier<PIPE_V>();
    Div(out, out, tmp, count);
    PipeBarrier<PIPE_V>();
    Muls(out, out, -1.0f, count);
    PipeBarrier<PIPE_V>();
    Adds(out, out, 1.0f, count);
    PipeBarrier<PIPE_V>();
}

// out = activation(gate, up); gate and up are dequantized fp32 tiles and are
// modified in place. Formulas follow the stock kernel's gated_activation.hpp.
__aicore__ inline void MegaMoeA3::Activate(const LocalTensor<float> &out, const LocalTensor<float> &gate,
                                           const LocalTensor<float> &up, int32_t count)
{
    const bool clampGate = (activation_ == kActSwigluClamp || activation_ == kActSwigluOai) && clamp_ > 0.0f;
    const bool clampUp =
        (activation_ == kActSwigluClamp || activation_ == kActSwigluStep || activation_ == kActSwigluOai) &&
        clamp_ > 0.0f;
    if (clampGate) {
        Mins(gate, gate, clamp_, count);  // gate = min(gate, c)
        PipeBarrier<PIPE_V>();
    }
    if (clampUp) {
        Maxs(up, up, -clamp_, count);  // up = clip(up, -c, c)
        PipeBarrier<PIPE_V>();
        Mins(up, up, clamp_, count);
        PipeBarrier<PIPE_V>();
    }
    if (activation_ == kActSwigluOai) {
        Adds(up, up, beta_, count);
        PipeBarrier<PIPE_V>();
        Muls(out, gate, -alpha_, count);
        PipeBarrier<PIPE_V>();
        Exp(out, out, count);
        PipeBarrier<PIPE_V>();
        Adds(out, out, 1.0f, count);
        PipeBarrier<PIPE_V>();
        Div(out, gate, out, count);
        PipeBarrier<PIPE_V>();
    } else if (activation_ == kActSitu) {
        LocalTensor<float> tmp = At<float>(oXt_);  // rowScale buffer, free during the activation
        if (beta_ != 0.0f) {
            // up = linearBeta * tanh(up / linearBeta)
            Muls(up, up, 1.0f / beta_, count);
            PipeBarrier<PIPE_V>();
            TanhExp(up, up, tmp, count);
            Muls(up, up, beta_, count);
            PipeBarrier<PIPE_V>();
        }
        // out = sigmoid(gate) * up
        Muls(out, gate, -1.0f, count);
        PipeBarrier<PIPE_V>();
        Exp(out, out, count);
        PipeBarrier<PIPE_V>();
        Adds(out, out, 1.0f, count);
        PipeBarrier<PIPE_V>();
        Div(out, up, out, count);
        PipeBarrier<PIPE_V>();
        // tmp = beta * tanh(gate / beta)
        if (alpha_ != 1.0f) {
            Muls(gate, gate, 1.0f / alpha_, count);
            PipeBarrier<PIPE_V>();
        }
        TanhExp(tmp, gate, up, count);
        if (alpha_ != 1.0f) {
            Muls(tmp, tmp, alpha_, count);
            PipeBarrier<PIPE_V>();
        }
        Mul(out, out, tmp, count);
        PipeBarrier<PIPE_V>();
        return;
    } else {
        Silu(out, gate, count);
        if (activation_ == kActSwigluStep && clamp_ > 0.0f) {
            Mins(out, out, clamp_, count);  // out = min(silu(gate), c)
            PipeBarrier<PIPE_V>();
        }
    }
    Mul(out, out, up, count);
    PipeBarrier<PIPE_V>();
}

// unitRowTab[u] = rows of the current batch that precede unit u; returns the batch row count.
__aicore__ inline void MegaMoeA3::FillUnitRows(int32_t uBegin, int32_t uEnd, int32_t *rowsOut)
{
    LocalTensor<int32_t> units = At<int32_t>(oUnits_);
    LocalTensor<int32_t> unitRowTab = At<int32_t>(oUnitRow_);
    int32_t rows = 0;
    for (int32_t u = uBegin; u < uEnd; ++u) {
        unitRowTab.SetValue(u, rows);
        rows += units.GetValue(u * 4 + 2);
    }
    *rowsOut = rows;
}

// GMM1 output -> dequantized, activated bf16 rows in wsAct (row-major [batchRows, I]).
__aicore__ inline void MegaMoeA3::EpilogueAct(int32_t uBegin, int32_t uEnd)
{
    const int32_t nBlocks = i_ / kTileN;
    const int32_t total = (uEnd - uBegin) * nBlocks;
    LocalTensor<int32_t> units = At<int32_t>(oUnits_);
    LocalTensor<int32_t> gateI = At<int32_t>(oXf_);
    LocalTensor<int32_t> upI = At<int32_t>(oXa_);
    LocalTensor<int32_t> outI = At<int32_t>(oXi_);
    LocalTensor<float> gate = gateI.ReinterpretCast<float>();
    LocalTensor<float> up = upI.ReinterpretCast<float>();
    LocalTensor<float> out = outI.ReinterpretCast<float>();
    LocalTensor<float> rowScale = At<float>(oXt_);
    LocalTensor<bfloat16_t> outB = At<bfloat16_t>(oXb_);
    LocalTensor<float> sbGate = At<float>(oMisc_);
    LocalTensor<float> sbUp = At<float>(oMisc_ + 1024);
    LocalTensor<float> sA = At<float>(oMisc_ + 2048);
    const int32_t rowStride = 2 * i_;
    const uint32_t c1Gap = static_cast<uint32_t>(rowStride - kTileN) * 4U;

    for (int32_t idx = aivIdx_; idx < total; idx += aivNum_) {
        const int32_t ui = uBegin + idx / nBlocks;
        const int32_t c = idx % nBlocks;
        const int32_t expert = units.GetValue(ui * 4);
        const int32_t rows = units.GetValue(ui * 4 + 2);
        const int32_t srcRow = units.GetValue(ui * 4 + 3);
        const int32_t unitRow = At<int32_t>(oUnitRow_).GetValue(ui);
        GM_ADDR s1 = reinterpret_cast<GM_ADDR>(TensorAddr<float>(expert, scale1_));
        LoadScales(s1 + static_cast<int64_t>(c) * kTileN * 4, sbGate);
        LoadScales(s1 + (i_ + static_cast<int64_t>(c) * kTileN) * 4, sbUp);
        GM_ADDR c1Base = c1_ + (static_cast<int64_t>(unitRow) * rowStride + static_cast<int64_t>(c) * kTileN) * 4;
        for (int32_t r0 = 0; r0 < rows; r0 += rbRows_) {
            const int32_t rb = Min32(rbRows_, rows - r0);
            const int64_t rowOff = static_cast<int64_t>(r0) * rowStride * 4;
            GmToUb2D(gateI.ReinterpretCast<uint8_t>(), c1Base + rowOff, static_cast<uint16_t>(rb), kTileN * 4U, c1Gap);
            GmToUb2D(upI.ReinterpretCast<uint8_t>(), c1Base + rowOff + static_cast<int64_t>(i_) * 4,
                     static_cast<uint16_t>(rb), kTileN * 4U, c1Gap);
            GmToUb(sA.ReinterpretCast<uint8_t>(), Win(me_) + offScaleA_ + static_cast<int64_t>(srcRow + r0) * 4,
                   static_cast<uint32_t>(rb) * 4U);
            PipeSync<HardEvent::MTE2_V>();
            PipeSync<HardEvent::MTE2_S>();
            // gate, up = int32 accumulator * row scale * channel scale
            for (int32_t r = 0; r < rb; ++r) {
                const float sa = sA.GetValue(r);
                Muls(rowScale, sbGate, sa, kTileN);
                PipeBarrier<PIPE_V>();
                Mul(gate[r * kTileN], gate[r * kTileN], rowScale, kTileN);
                PipeBarrier<PIPE_V>();
                Muls(rowScale, sbUp, sa, kTileN);
                PipeBarrier<PIPE_V>();
                Mul(up[r * kTileN], up[r * kTileN], rowScale, kTileN);
                PipeBarrier<PIPE_V>();
            }
            const int32_t count = rb * kTileN;
            Activate(out, gate, up, count);
            Cast(outB, out, RoundMode::CAST_RINT, count);
            PipeBarrier<PIPE_V>();
            PipeSync<HardEvent::V_MTE3>();
            UbToGm2D(act_ + (static_cast<int64_t>(unitRow + r0) * i_ + static_cast<int64_t>(c) * kTileN) * 2,
                     outB.ReinterpretCast<uint8_t>(), static_cast<uint16_t>(rb), kTileN * 2U,
                     static_cast<uint32_t>(i_ - kTileN) * 2U);
            PipeSync<HardEvent::MTE3_V>();
            PipeSync<HardEvent::MTE3_MTE2>();
        }
    }
}

// bf16 activation rows -> int8 rows plus a per-row dequant scale in wsS2.
__aicore__ inline void MegaMoeA3::QuantizeActRows(int32_t rows)
{
    LocalTensor<int32_t> pair = At<int32_t>(oMisc_ + 2560);
    for (int32_t r = aivIdx_; r < rows; r += aivNum_) {
        const float scale = QuantizeRow(act_ + static_cast<int64_t>(r) * i_ * 2, i_);
        union {
            float f;
            int32_t i;
        } scaleBits;
        scaleBits.f = scale;
        pair.SetValue(0, scaleBits.i);
        // QuantizeRow left the int8 row in oXq_ and synced the vector pipe.
        PipeSync<HardEvent::V_MTE3>();
        PipeSync<HardEvent::S_MTE3>();
        UbToGm(a2_ + static_cast<int64_t>(r) * i_, At<uint8_t>(oXq_), static_cast<uint32_t>(i_));
        UbToGm(s2_ + static_cast<int64_t>(r) * 4, pair.ReinterpretCast<uint8_t>(), 4);
        PipeSync<HardEvent::MTE3_S>();
    }
}

// GMM2 output -> bf16 rows in wsY (row-major [batchRows, H]).
__aicore__ inline void MegaMoeA3::EpilogueDequant(int32_t uBegin, int32_t uEnd)
{
    const int32_t nBlocks = h_ / kTileN;
    const int32_t total = (uEnd - uBegin) * nBlocks;
    LocalTensor<int32_t> units = At<int32_t>(oUnits_);
    LocalTensor<int32_t> cI = At<int32_t>(oXf_);
    LocalTensor<float> cF = cI.ReinterpretCast<float>();
    LocalTensor<float> rowScale = At<float>(oXt_);
    LocalTensor<bfloat16_t> outB = At<bfloat16_t>(oXb_);
    LocalTensor<float> sb = At<float>(oMisc_);
    LocalTensor<float> s2 = At<float>(oMisc_ + 2048);

    for (int32_t idx = aivIdx_; idx < total; idx += aivNum_) {
        const int32_t ui = uBegin + idx / nBlocks;
        const int32_t c = idx % nBlocks;
        const int32_t expert = units.GetValue(ui * 4);
        const int32_t rows = units.GetValue(ui * 4 + 2);
        const int32_t unitRow = At<int32_t>(oUnitRow_).GetValue(ui);
        LoadScales(reinterpret_cast<GM_ADDR>(TensorAddr<float>(expert, scale2_)) + static_cast<int64_t>(c) * kTileN * 4,
                   sb);
        for (int32_t r0 = 0; r0 < rows; r0 += rbRows_) {
            const int32_t rb = Min32(rbRows_, rows - r0);
            GmToUb2D(cI.ReinterpretCast<uint8_t>(),
                     c2_ + (static_cast<int64_t>(unitRow + r0) * h_ + static_cast<int64_t>(c) * kTileN) * 4,
                     static_cast<uint16_t>(rb), kTileN * 4U, static_cast<uint32_t>(h_ - kTileN) * 4U);
            GmToUb(s2.ReinterpretCast<uint8_t>(), s2_ + static_cast<int64_t>(unitRow + r0) * 4,
                   static_cast<uint32_t>(rb) * 4U);
            PipeSync<HardEvent::MTE2_V>();
            PipeSync<HardEvent::MTE2_S>();
            // cF = int32 accumulator * row scale * channel scale
            for (int32_t r = 0; r < rb; ++r) {
                Muls(rowScale, sb, s2.GetValue(r), kTileN);
                PipeBarrier<PIPE_V>();
                Mul(cF[r * kTileN], cF[r * kTileN], rowScale, kTileN);
                PipeBarrier<PIPE_V>();
            }
            const int32_t count = rb * kTileN;
            Cast(outB, cF, RoundMode::CAST_RINT, count);
            PipeBarrier<PIPE_V>();
            PipeSync<HardEvent::V_MTE3>();
            UbToGm2D(yWs_ + (static_cast<int64_t>(unitRow + r0) * h_ + static_cast<int64_t>(c) * kTileN) * 2,
                     outB.ReinterpretCast<uint8_t>(), static_cast<uint16_t>(rb), kTileN * 2U,
                     static_cast<uint32_t>(h_ - kTileN) * 2U);
            PipeSync<HardEvent::MTE3_V>();
            PipeSync<HardEvent::MTE3_MTE2>();
        }
    }
}

// Rows [rowLo, rowHi) of one batch are the expert outputs of (token, k) pairs of
// several source ranks. The pair index travelled with the row; the source rank is
// derived from the counts. Empty slots (meta < 0) carry no payload.
__aicore__ inline void MegaMoeA3::PushRows(int32_t rowLo, int32_t rowHi)
{
    LocalTensor<int32_t> rowBase = At<int32_t>(oMeta_ + Align(static_cast<int64_t>(e_) * 4));
    LocalTensor<int32_t> full = At<int32_t>(oFull_);
    LocalTensor<int32_t> meta = At<int32_t>(oMisc_ + 2560);
    LocalTensor<uint8_t> row = At<uint8_t>(oXb_);
    for (int32_t r = rowLo + aivIdx_; r < rowHi; r += aivNum_) {
        GmToUb(meta.ReinterpretCast<uint8_t>(), Win(me_) + offMetaA_ + static_cast<int64_t>(r) * 4, 4);
        PipeSync<HardEvent::MTE2_S>();
        const int32_t pairIndex = meta.GetValue(0);
        if (pairIndex < 0) {
            continue;
        }
        int32_t e = 0;
        while (e + 1 < e_ && rowBase.GetValue(e + 1) <= r) {
            ++e;
        }
        const int32_t inExpert = r - rowBase.GetValue(e);
        int32_t src = p_ - 1;
        int32_t acc = 0;
        for (int32_t s = 0; s < p_; ++s) {
            acc += full.GetValue(s * eg_ + me_ * e_ + e);
            if (acc > inExpert) {
                src = s;
                break;
            }
        }
        // The batch-local row offset indexes wsY.
        GmToUb(row, yWs_ + static_cast<int64_t>(r - rowLo) * h_ * 2, static_cast<uint32_t>(h_) * 2U);
        PipeSync<HardEvent::MTE2_MTE3>();
        UbToGm(Win(src) + offD_ + static_cast<int64_t>(pairIndex) * h_ * 2, row, static_cast<uint32_t>(h_) * 2U);
        PipeSync<HardEvent::MTE3_MTE2>();
    }
    PipeSync<HardEvent::MTE3_S>();
}

// y[t] = sum_k w[t, k] * D[t * K + k]; rows without a routed pair are zero.
__aicore__ inline void MegaMoeA3::PhaseCombine()
{
    LocalTensor<float> acc = At<float>(oXf_);
    LocalTensor<float> rowF = At<float>(oXa_);
    LocalTensor<bfloat16_t> rowB = At<bfloat16_t>(oXb_);
    LocalTensor<bfloat16_t> outB = At<bfloat16_t>(oXt_);
    for (int32_t t = aivIdx_; t < cap_; t += aivNum_) {
        bool any = false;
        if (TokenActive(t)) {
            Duplicate(acc, 0.0f, h_);
            PipeBarrier<PIPE_V>();
            for (int32_t kk = 0; kk < k_; ++kk) {
                const float w = RouteWeight(t, kk);
                if (w == 0.0f) {
                    continue;
                }
                any = true;
                GmToUb(rowB.ReinterpretCast<uint8_t>(), Win(me_) + offD_ + (static_cast<int64_t>(t) * k_ + kk) * h_ * 2,
                       static_cast<uint32_t>(h_) * 2U);
                PipeSync<HardEvent::MTE2_V>();
                Cast(rowF, rowB, RoundMode::CAST_NONE, h_);
                PipeBarrier<PIPE_V>();
                Muls(rowF, rowF, w, h_);
                PipeBarrier<PIPE_V>();
                Add(acc, acc, rowF, h_);
                PipeBarrier<PIPE_V>();
                PipeSync<HardEvent::V_MTE2>();
            }
        }
        if (any) {
            Cast(outB, acc, RoundMode::CAST_RINT, h_);
        } else {
            Duplicate(outB, static_cast<bfloat16_t>(0.0f), h_);
        }
        PipeBarrier<PIPE_V>();
        PipeSync<HardEvent::V_MTE3>();
        UbToGm(y_ + static_cast<int64_t>(t) * h_ * 2, outB.ReinterpretCast<uint8_t>(), static_cast<uint32_t>(h_) * 2U);
        PipeSync<HardEvent::MTE3_V>();
        PipeSync<HardEvent::MTE3_MTE2>();
    }
}

__aicore__ inline void MegaMoeA3::ProcessAiv()
{
    InitUbLayout(true);
    pipe_->InitBuffer(ubBuf_, static_cast<uint32_t>(ubBytes_));
    ub_ = ubBuf_.Get<uint8_t>();
    LoadWindowTable();
    MarkTime(TIME_AIV_ENTRY, aivIdx_);
    MarkStage(1);

    if (probe_ == 5) {
        return;  // entry only: nothing but the mark above has run
    }
    // Call epoch: one persistent counter per communicator, incremented on device.
    LocalTensor<int32_t> epochLocal = At<int32_t>(oMisc_ + 3072);
    if (probe_ == 7) {
        // Barrier only, so its own failure is separable from the epoch copies.
        SyncAll<true>();
        MarkStage(2);
        return;
    }
    if (probe_ == 8) {
        // Same barrier with the cube cores joining: tells apart "AIV-only mode is
        // unusable here" from "the barrier itself is unusable".
        SyncAll<false>();
        MarkStage(2);
        return;
    }
    if (aivIdx_ == 0) {
        GmToUb(epochLocal.ReinterpretCast<uint8_t>(), epochTensor_, 4);
        PipeSync<HardEvent::MTE2_S>();
        epoch_ = epochLocal.GetValue(0) + 1;
        epochLocal.SetValue(0, epoch_);
        PipeSync<HardEvent::S_MTE3>();
        UbToGm(epochTensor_, epochLocal.ReinterpretCast<uint8_t>(), 4);
        UbToGm(wsEpoch_, epochLocal.ReinterpretCast<uint8_t>(), 4);
        PipeSync<HardEvent::MTE3_S>();
    }
    if (probe_ == 6) {
        return;  // epoch written, barrier not entered
    }
    SyncAll<true>();
    MarkStage(2);
    if (probe_ == 1) {
        return;
    }
    GmToUb(epochLocal.ReinterpretCast<uint8_t>(), wsEpoch_, 4);
    PipeSync<HardEvent::MTE2_S>();
    epoch_ = epochLocal.GetValue(0);
    tag_ = EpochTag(epoch_);

    PhaseCountLocal();
    SyncAll<true>();
    MarkStage(3);
    PhaseExchangeCounts();
    MarkTime(TIME_AIV_COUNTS, aivIdx_);
    MarkStage(5);
    PhaseDispatch();
    MarkTime(TIME_AIV_ROWS, aivIdx_);

    // Unit plan of the received rows; identical to the plan of the cube cores.
    LocalTensor<int32_t> units = At<int32_t>(oUnits_);
    LocalTensor<int32_t> batchEnd = At<int32_t>(oBatch_);
    const int32_t nUnits =
        BuildUnits(At<int32_t>(oMeta_), At<int32_t>(oMeta_ + Align(static_cast<int64_t>(e_) * 4)), units);
    const int32_t nBatches = BuildBatches(units, nUnits, batchEnd);

    int32_t uBegin = 0;
    int32_t batchRowBase = 0;
    for (int32_t b = 0; b < nBatches; ++b) {
        const int32_t uEnd = batchEnd.GetValue(b);
        int32_t rows = 0;
        FillUnitRows(uBegin, uEnd, &rows);
        CrossCoreWaitFlag<0x2>(FLAG_GMM1_DONE);
        MarkStage(7);
        if (probe_ == 4) {
            return;
        }
        SyncAll<true>();
        if (b + 1 == nBatches) {
            MarkTime(TIME_AIV_GMM1, aivIdx_);
        }
        EpilogueAct(uBegin, uEnd);
        SyncAll<true>();
        QuantizeActRows(rows);
        SyncAll<true>();
        CrossCoreSetFlag<0x2, PIPE_MTE3>(FLAG_A2_READY);
        MarkStage(8);
        if (b + 1 == nBatches) {
            MarkTime(TIME_AIV_A2, aivIdx_);
        }
        CrossCoreWaitFlag<0x2>(FLAG_GMM2_DONE);
        MarkStage(9);
        SyncAll<true>();
        if (b + 1 == nBatches) {
            MarkTime(TIME_AIV_GMM2, aivIdx_);
        }
        EpilogueDequant(uBegin, uEnd);
        SyncAll<true>();
        // wsY only holds one batch, so its rows are pushed before the next batch reuses it.
        PushRows(batchRowBase, batchRowBase + rows);
        SyncAll<true>();
        batchRowBase += rows;
        uBegin = uEnd;
    }
    MarkStage(10);
    if (aivIdx_ < p_) {
        SetFlag(aivIdx_, 2 * kFlagStride);
    }
    MarkTime(TIME_AIV_PUSHED, aivIdx_);
    MarkStage(11);
    WaitFlags(2 * kFlagStride, p_);
    MarkTime(TIME_AIV_DREADY, aivIdx_);
    MarkStage(12);
    PhaseCombine();
    MarkTime(TIME_AIV_DONE, aivIdx_);
    MarkStage(13);
}

// ======================================================================== cube side

// C1[unitRow .. +rows, block * 256 .. +256] = A_exp[srcRow .. +rows] * W1[e][:, block cols]
__aicore__ inline void MegaMoeA3::RunGmm1(int32_t expert, int32_t rows, int32_t srcRow, int32_t block, int32_t unitRow)
{
    // Every weight block is read exactly once per call, so it is not cached in L2.
    bGm_.SetGlobalBuffer(TensorAddr<int8_t>(expert, weight1_) + NzColOffset(block, h_));
    bGm_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    aGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(Win(me_) + offA_ + static_cast<int64_t>(srcRow) * h_));
    mm_.SetOrgShape(rows, 2 * i_, h_);
    mm_.SetSingleShape(rows, kTileN, h_);
    mm_.SetTensorA(aGm_[0], false);
    mm_.SetTensorB(bGm_, false);
    mm_.template IterateAll<false>(c1Gm_[static_cast<int64_t>(unitRow) * 2 * i_ + static_cast<int64_t>(block) * kTileN],
                                   0);
}

// C2[unitRow .. +rows, block * 256 .. +256] = A2[unitRow .. +rows] * W2[e][:, block cols]
__aicore__ inline void MegaMoeA3::RunGmm2(int32_t expert, int32_t rows, int32_t block, int32_t unitRow)
{
    bGm_.SetGlobalBuffer(TensorAddr<int8_t>(expert, weight2_) + NzColOffset(block, i_));
    bGm_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    aGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(a2_ + static_cast<int64_t>(unitRow) * i_));
    mm_.SetOrgShape(rows, h_, i_);
    mm_.SetSingleShape(rows, kTileN, i_);
    mm_.SetTensorA(aGm_[0], false);
    mm_.SetTensorB(bGm_, false);
    mm_.template IterateAll<false>(c2Gm_[static_cast<int64_t>(unitRow) * h_ + static_cast<int64_t>(block) * kTileN], 0);
}

// Streams this core's first GMM1 weight blocks through L2 while the dispatched
// rows are still in flight; the Matmul then reads them from L2.
//
// A 256-column block of a fractal-NZ [K, N] int8 matrix is 256 * AlignUp16(K)
// contiguous bytes: its eight 32-column fractals are adjacent because the
// column fractal is the outer dimension of the NZ layout.
__aicore__ inline void MegaMoeA3::PrefetchWeights(const LocalTensor<int32_t> &units, int32_t uEnd)
{
    if (prefetch_ == 0 || uEnd == 0) {
        return;
    }
    const int32_t nBlocks = 2 * i_ / kTileN;
    const int64_t tileBytes = static_cast<int64_t>(kTileN) * ((h_ + 15) / 16 * 16);
    const int64_t chunkBytes = 64 * 1024;
    TBuf<TPosition::VECCALC> buf;
    pipe_->InitBuffer(buf, static_cast<uint32_t>(chunkBytes));
    LocalTensor<uint8_t> ub = buf.Get<uint8_t>();
    const int32_t totalTiles = uEnd * nBlocks;
    int32_t done = 0;
    for (int32_t t = cubeIdx_; t < totalTiles && done < 2; t += cubeNum_, ++done) {
        GlobalTensor<uint8_t> g;
        g.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(
            TensorAddr<int8_t>(units.GetValue((t / nBlocks) * 4), weight1_) + NzColOffset(t % nBlocks, h_)));
        g.SetL2CacheHint(CacheMode::CACHE_MODE_NORMAL);
        for (int64_t off = 0; off < tileBytes; off += chunkBytes) {
            const int64_t rest = tileBytes - off;
            const uint32_t bytes = static_cast<uint32_t>(rest < chunkBytes ? rest : chunkBytes);
            DataCopyPad(ub, g[off], DataCopyExtParams{1, bytes, 0, 0, 0},
                        DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
            PipeSync<HardEvent::MTE2_S>();
        }
    }
}

__aicore__ inline void MegaMoeA3::ProcessAic()
{
    mm_.SetSubBlockIdx(0);
    mm_.Init(&td_->mm, pipe_);
    MarkTime(TIME_AIC_ENTRY, cubeIdx_);

    InitUbLayout(false);
    pipe_->InitBuffer(ubBuf_, static_cast<uint32_t>(ubBytes_));
    ub_ = ubBuf_.Get<uint8_t>();
    LoadWindowTable();
    c1Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(c1_));
    c2Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(c2_));

    MarkStage(1);
    if (probe_ == 8) {
        SyncAll<false>();
        MarkStage(2);
        return;
    }
    if (probe_ >= 1 && probe_ <= 7) {
        // Stages 1..7 measure the vector side only; it stops before it needs this
        // core, so waiting for a flag here would hang.
        return;
    }
    CrossCoreWaitFlag<0x2>(FLAG_COUNTS);
    MarkStage(2);
    LocalTensor<int32_t> cnt = At<int32_t>(oFull_);
    LocalTensor<int32_t> m = At<int32_t>(oMeta_);
    LocalTensor<int32_t> rowBase = At<int32_t>(oMeta_ + Align(static_cast<int64_t>(e_) * 4));
    LocalTensor<int32_t> units = At<int32_t>(oUnits_);
    LocalTensor<int32_t> batchEnd = At<int32_t>(oBatch_);
    GmToUb(cnt.ReinterpretCast<uint8_t>(), wsCounts_, static_cast<uint32_t>(p_) * e_ * 4U);
    PipeSync<HardEvent::MTE2_S>();
    int32_t base = 0;
    for (int32_t e = 0; e < e_; ++e) {
        int32_t rows = 0;
        for (int32_t s = 0; s < p_; ++s) {
            rows += cnt.GetValue(s * e_ + e);
        }
        m.SetValue(e, rows);
        rowBase.SetValue(e, base);
        base += rows;
    }
    const int32_t nUnits = BuildUnits(m, rowBase, units);
    const int32_t nBatches = BuildBatches(units, nUnits, batchEnd);
    MarkTime(TIME_AIC_COUNTS, cubeIdx_);

    PrefetchWeights(units, nBatches > 0 ? batchEnd.GetValue(0) : 0);

    CrossCoreWaitFlag<0x2>(FLAG_A_READY);
    MarkStage(3);
    MarkTime(TIME_AIC_ROWS, cubeIdx_);

    const int32_t nb1 = 2 * i_ / kTileN;
    const int32_t nb2 = h_ / kTileN;
    int32_t uBegin = 0;
    for (int32_t b = 0; b < nBatches; ++b) {
        const int32_t uEnd = batchEnd.GetValue(b);
        // Tiles are numbered over the whole batch, so the column blocks of one
        // expert spread over all cube cores.
        int32_t batchRows = 0;
        FillUnitRows(uBegin, uEnd, &batchRows);
        LocalTensor<int32_t> unitRowTab = At<int32_t>(oUnitRow_);
        int32_t tile = 0;
        for (int32_t u = uBegin; u < uEnd; ++u) {
            const int32_t expert = units.GetValue(u * 4);
            const int32_t rows = units.GetValue(u * 4 + 2);
            const int32_t srcRow = units.GetValue(u * 4 + 3);
            const int32_t unitRow = unitRowTab.GetValue(u);
            for (int32_t c = 0; c < nb1; ++c, ++tile) {
                if (tile % cubeNum_ == cubeIdx_) {
                    RunGmm1(expert, rows, srcRow, c, unitRow);
                }
            }
        }
        PipeBarrier<PIPE_ALL>();
        CrossCoreSetFlag<0x2, PIPE_FIX>(FLAG_GMM1_DONE);
        MarkStage(4);
        if (probe_ == 4) {
            return;
        }
        if (b + 1 == nBatches) {
            MarkTime(TIME_AIC_GMM1, cubeIdx_);
        }

        CrossCoreWaitFlag<0x2>(FLAG_A2_READY);
        MarkStage(5);
        if (b + 1 == nBatches) {
            MarkTime(TIME_AIC_A2, cubeIdx_);
        }
        tile = 0;
        for (int32_t u = uBegin; u < uEnd; ++u) {
            const int32_t expert = units.GetValue(u * 4);
            const int32_t rows = units.GetValue(u * 4 + 2);
            const int32_t unitRow = unitRowTab.GetValue(u);
            for (int32_t c = 0; c < nb2; ++c, ++tile) {
                if (tile % cubeNum_ == cubeIdx_) {
                    RunGmm2(expert, rows, c, unitRow);
                }
            }
        }
        PipeBarrier<PIPE_ALL>();
        CrossCoreSetFlag<0x2, PIPE_FIX>(FLAG_GMM2_DONE);
        MarkStage(6);
        if (b + 1 == nBatches) {
            MarkTime(TIME_AIC_GMM2, cubeIdx_);
        }
        uBegin = uEnd;
    }
}

}  // namespace mega_moe_a3

#endif  // SGL_MEGA_MOE_A3_KERNEL_H
