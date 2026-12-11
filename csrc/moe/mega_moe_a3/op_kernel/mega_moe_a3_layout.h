/**
 * Copyright (c) 2026. Licensed under the Apache License, Version 2.0.
 *
 * \file mega_moe_a3_layout.h
 * \brief Pure C++ layout and scheduling helpers for mega_moe_a3.
 *
 * Everything here is host-compilable (no AscendC, no NPU), so the symmetric
 * window layout, the workspace layout and the unit/batch plan are covered by a
 * plain g++/clang++ unit test under tests/cpp. The kernel calls the same
 * functions on device, which keeps host and device arithmetic identical.
 *
 * Row order of the dispatched token buffer (window region A):
 *
 *   row = rowBase[e] + rowOff[e][s] + q
 *
 *   e  : local expert index on the receiving rank
 *   s  : source rank
 *   q  : index of the pair among the source rank's pairs for expert e, in
 *        (token asc, topk asc) order on the source rank
 *
 * Every rank derives the same table from the all-to-all exchanged counts, so
 * the source rank can write each row to its final position in one copy.
 */

#ifndef SGL_MEGA_MOE_A3_LAYOUT_H
#define SGL_MEGA_MOE_A3_LAYOUT_H

#include <cstdint>

namespace mega_moe_a3 {

constexpr int64_t kAlign = 512;                        // byte alignment of every window/workspace region
constexpr int64_t kHeadReserved = 16 * 1024 * 1024;    // HCCL head area of the symmetric window; left untouched
constexpr int64_t kTailReserved = 1024 * 1024;         // HCCL tail sync area; left untouched
constexpr int64_t kMaxRowBatch = 2048;                 // rows processed by one pass of the GMM1/act/GMM2 pipeline
constexpr int32_t kTileM = 128;                        // rows per expert M-tile
constexpr int32_t kTileN = 256;                        // weight columns per Matmul call
constexpr int32_t kFlagStride = 512;                   // byte distance between the three flag groups

constexpr int32_t kActSwiglu = 0;
constexpr int32_t kActSwigluClamp = 1;
constexpr int32_t kActSwigluStep = 2;
constexpr int32_t kActSwigluOai = 3;
constexpr int32_t kActSitu = 4;

inline int64_t AlignUp(int64_t v, int64_t a)
{
    return (v + a - 1) / a * a;
}

inline int32_t MinI32(int32_t a, int32_t b)
{
    return a < b ? a : b;
}

struct WindowLayout {
    int64_t maxRecvRows;  // cap * P * K: every pair of every rank may target one rank
    int64_t offA;         // int8 [maxRecvRows, H]
    int64_t offScaleA;    // float[maxRecvRows]: dequant scale of each received row
    int64_t offMetaA;     // int32[maxRecvRows]: (token * K + k) index of each received row
    int64_t offD;         // bf16 [cap * K, H]
    int64_t offCounts;    // int32 [P, E * P]
    int64_t offFlags;     // cntFlags (+0), aFlags (+512), dFlags (+1024): int64[P] epoch tags
    int64_t end;
    bool fits;
};

inline WindowLayout ComputeWindowLayout(int64_t cap, int64_t epSize, int64_t topk, int64_t hidden, int64_t numExperts,
                                        int64_t winSize)
{
    WindowLayout w{};
    w.maxRecvRows = cap * epSize * topk;
    w.offA = kHeadReserved;
    w.offScaleA = AlignUp(w.offA + w.maxRecvRows * hidden, kAlign);
    w.offMetaA = AlignUp(w.offScaleA + w.maxRecvRows * 4, kAlign);
    w.offD = AlignUp(w.offMetaA + w.maxRecvRows * 4, kAlign);
    w.offCounts = AlignUp(w.offD + cap * topk * hidden * 2, kAlign);
    w.offFlags = AlignUp(w.offCounts + epSize * numExperts * 4, kAlign);
    w.end = w.offFlags + 3 * kFlagStride;
    w.fits = w.end + kTailReserved <= winSize;
    return w;
}

struct WorkspaceLayout {
    int64_t part;    // int32 [nAivMax][E * P] per-core partial counts
    int64_t counts;  // int32 [P][E] counts of the local experts
    int64_t epoch;   // int32
    int64_t time;    // int64 [16][128]
    int64_t c1;      // int32 [rowBatch, 2I]
    int64_t act;     // bf16 [rowBatch, I]
    int64_t a2;      // int8 [rowBatch, I]
    int64_t s2;      // float [rowBatch]
    int64_t c2;      // int32 [rowBatch, H]
    int64_t y;       // bf16 [rowBatch, H]
    int64_t rowBatch;
    int64_t total;
};

inline WorkspaceLayout ComputeWorkspaceLayout(int64_t epSize, int64_t localExperts, int64_t numExperts, int64_t hidden,
                                              int64_t inter, int64_t maxRecvRows, int64_t nAivMax)
{
    WorkspaceLayout s{};
    int64_t off = 0;
    s.part = off;
    off += AlignUp(nAivMax * numExperts * 4, kAlign);
    s.counts = off;
    off += AlignUp(epSize * localExperts * 4, kAlign);
    s.epoch = off;
    off += kAlign;
    s.time = off;
    off += AlignUp(16 * 128 * 8, kAlign);
    s.rowBatch = maxRecvRows < kMaxRowBatch ? maxRecvRows : kMaxRowBatch;
    if (s.rowBatch < kTileM) {
        s.rowBatch = kTileM;
    }
    s.c1 = off;
    off += AlignUp(s.rowBatch * 2 * inter * 4, kAlign);
    s.act = off;
    off += AlignUp(s.rowBatch * inter * 2, kAlign);
    s.a2 = off;
    off += AlignUp(s.rowBatch * inter, kAlign);
    s.s2 = off;
    off += AlignUp(s.rowBatch * 4, kAlign);
    s.c2 = off;
    off += AlignUp(s.rowBatch * hidden * 4, kAlign);
    s.y = off;
    off += AlignUp(s.rowBatch * hidden * 2, kAlign);
    s.total = off;
    return s;
}

// One expert M-tile: `rows` received rows of local expert `expert`, starting at window row `srcRow`.
struct Unit {
    int32_t expert;
    int32_t mtile;
    int32_t rows;
    int32_t srcRow;
};

// m[e] = rows of local expert e, rowBase[e] = first window row of expert e.
// cnt is [P][E], cnt[s * E + e] = pairs sent by source rank s to local expert e.
inline void ExpertTotals(const int32_t* cnt, int32_t epSize, int32_t localExperts, int32_t* m, int32_t* rowBase)
{
    int32_t base = 0;
    for (int32_t e = 0; e < localExperts; ++e) {
        int32_t total = 0;
        for (int32_t s = 0; s < epSize; ++s) {
            total += cnt[s * localExperts + e];
        }
        m[e] = total;
        rowBase[e] = base;
        base += total;
    }
}

// Units in (expert asc, M-tile asc) order. Returns the unit count; -1 if it exceeds maxUnits.
inline int32_t BuildUnits(const int32_t* m, const int32_t* rowBase, int32_t localExperts, Unit* units, int32_t maxUnits)
{
    int32_t n = 0;
    for (int32_t e = 0; e < localExperts; ++e) {
        for (int32_t off = 0; off < m[e]; off += kTileM) {
            if (n >= maxUnits) {
                return -1;
            }
            units[n].expert = e;
            units[n].mtile = off / kTileM;
            units[n].rows = m[e] - off < kTileM ? m[e] - off : kTileM;
            units[n].srcRow = rowBase[e] + off;
            ++n;
        }
    }
    return n;
}

// Upper bound on units for a received-row count.
inline int32_t MaxUnits(int32_t localExperts, int64_t maxRecvRows)
{
    return static_cast<int32_t>(localExperts + (maxRecvRows + kTileM - 1) / kTileM);
}

// Batches are maximal runs of whole units whose row sum is at most rowBatch.
// batchEnd[b] is the index one past the last unit of batch b. Returns the batch count.
inline int32_t BuildBatches(const Unit* units, int32_t nUnits, int32_t rowBatch, int32_t* batchEnd, int32_t maxBatches)
{
    int32_t n = 0;
    int32_t acc = 0;
    for (int32_t u = 0; u < nUnits; ++u) {
        if (acc > 0 && acc + units[u].rows > rowBatch) {
            if (n >= maxBatches) {
                return -1;
            }
            batchEnd[n++] = u;
            acc = 0;
        }
        acc += units[u].rows;
    }
    if (acc > 0) {
        if (n >= maxBatches) {
            return -1;
        }
        batchEnd[n++] = nUnits;
    }
    return n;
}

// Rows of the batch that precede unit u.
inline int32_t RowsBefore(const Unit* units, int32_t uBegin, int32_t u)
{
    int32_t rows = 0;
    for (int32_t i = uBegin; i < u; ++i) {
        rows += units[i].rows;
    }
    return rows;
}

// Source rank of the received row `offsetInExpert` of local expert e.
inline int32_t RowSource(const int32_t* cnt, int32_t epSize, int32_t localExperts, int32_t e, int32_t offsetInExpert)
{
    int32_t acc = 0;
    for (int32_t s = 0; s < epSize; ++s) {
        acc += cnt[s * localExperts + e];
        if (acc > offsetInExpert) {
            return s;
        }
    }
    return epSize - 1;
}

}  // namespace mega_moe_a3

#endif  // SGL_MEGA_MOE_A3_LAYOUT_H
