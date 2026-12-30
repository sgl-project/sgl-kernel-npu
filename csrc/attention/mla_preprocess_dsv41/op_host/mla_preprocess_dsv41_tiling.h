#pragma once

#include <algorithm>
#include "../op_kernel/compact.h"

namespace Dsv41 {
inline uint64_t TilingKey(const MlaPreprocessDsv41TilingData &cfg)
{
    return !cfg.joint && cfg.quant && cfg.nz && cfg.tiling.nzFirst && !cfg.returnKv ? 1 : 0;
}

inline uint32_t CeilDiv(uint32_t n, uint32_t d)
{
    return (n + d - 1) / d;
}

// The service loads complete K panels, including the final one. K must divide
// evenly and every panel must fit both halves of the A1/B1 ping-pong buffers.
inline Projection PlanProjection(uint32_t rows, uint32_t span, uint32_t k, bool int8)
{
    const uint32_t elem = int8 ? 1 : 2;
    const uint32_t baseK = 256 / elem;
    const uint32_t panel = std::max(CeilDiv(rows, 16) * 16, std::min(span, MaxCols));
    const uint32_t limit = L1PanelBytes / (panel * elem);
    uint32_t step = std::min(k, limit) / baseK;
    while ((k / baseK) % step != 0) {
        --step;
    }
    return {span, step * baseK};
}

// The caller checks rows > 0, 1 <= heads <= 64 and blocks > 0.
inline Tiling MakeTiling(uint32_t rows, uint32_t heads, uint32_t blocks, bool quant, bool dynamic, bool nz = false,
                         bool nzFirst = false)
{
    Tiling t{};
    t.tileRows = dynamic ? std::min(rows, MaxRows) : 32;
    const uint32_t width = heads * Dim;
    if (dynamic) {
        // WQA and WKV share one wave of cores. Keep 128-column round-robin
        // distribution if the two projections cannot fit in a single wave.
        uint32_t qa = std::clamp(CeilDiv(Rank + Dim, blocks * 16) * 16, 64U, MaxCols);
        uint32_t qaBlocks = CeilDiv(Rank, qa);
        uint32_t kv = MaxCols;
        if (blocks > qaBlocks) {
            kv = std::clamp(CeilDiv(Dim, (blocks - qaBlocks) * 16) * 16, 64U, MaxCols);
        }
        // Split WQB independently. Both INT8 layouts use 32-element C0.
        const uint32_t align = quant ? 32 : 16;
        const uint32_t qb = CeilDiv(width, blocks * align) * align;
        t.qa = PlanProjection(t.tileRows, qa, Hidden, false);
        t.kv = PlanProjection(t.tileRows, kv, Hidden, false);
        t.qb = PlanProjection(t.tileRows, qb, Rank, quant);
    } else {
        t.qa = t.kv = {MaxCols, 512};
        t.qb = {MaxCols, 256};
    }
    t.kvFirst = CeilDiv(Rank, t.qa.span) % blocks;

    t.nzFirst = nzFirst;
    t.firstRows = std::min(rows, t.tileRows);
    t.batchHeads = 1;
    // The two-stage plan needs an integral wave of complete heads. Other
    // platforms and layouts retain the original independent N partitions.
    if (dynamic && quant && nz && (blocks == 20 || blocks == 24) &&
        (heads == 8 || heads == 16 || heads == 32 || heads == 64)) {
        const uint32_t wave = blocks * MaxCols / Dim;
        t.firstHeads = (heads + wave) / (2 * wave) * wave;
        t.qa.span = CeilDiv(Rank, 16 * blocks) * 16;
        t.kv.span = CeilDiv(Dim, 16 * blocks) * 16;
        t.kvFirst = 0;

        // Balance exactly two tiles. Do not change the workspace pitch or K steps.
        uint32_t largest = t.tileRows;
        if (rows > MaxRows && rows <= 2 * MaxRows) {
            t.firstRows = ((rows + 16) / 32) * 16;
            largest = std::max(t.firstRows, rows - t.firstRows);
        }
        t.preloadQbInput = CeilDiv(largest, 16) * 16 * Rank <= L1PanelBytes;

        // Each AIC owns two vector workers. Size batches by the longer stage.
        const uint32_t stageHeads = std::max(t.firstHeads, heads - t.firstHeads);
        const uint32_t tasks = CeilDiv(largest * stageHeads, 2 * blocks);
        t.batchHeads = tasks <= 1 ? 1 : (tasks == 2 ? 2 : 4);
        // At 32 local heads the measured crossover lies between 32 and 35 rows.
        t.pingPong = largest * heads > 1024;
    }

    // The last tile uses the same offsets as the first, even for one live row.
    t.kvOffset = t.tileRows * Rank * 2;
    t.quantOffset = t.kvOffset + t.tileRows * Dim * 2;
    t.scaleOffset = t.quantOffset + t.tileRows * Rank;
    t.accOffset = t.scaleOffset + t.tileRows * ScaleStride * 4;
    t.workspaceBytes = quant ? t.accOffset + t.tileRows * width * 4 : t.quantOffset;
    return t;
}
}  // namespace Dsv41
