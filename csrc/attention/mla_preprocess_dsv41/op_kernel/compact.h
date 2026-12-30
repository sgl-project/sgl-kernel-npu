#pragma once

#include "mla_preprocess_dsv41_tiling_data.h"

namespace Dsv41 {
// Preserve the host plan exactly. Only bounded fields share a word.
struct CompactConfig {
    uint32_t rows, heads, blocks, cacheRows;
    float eps;
    uint32_t flags;
    uint32_t qa, kv, qb;
    uint32_t sizes;
    uint32_t kvFirst;
    uint32_t kvOffset, quantOffset, scaleOffset, accOffset, workspaceBytes;
};

static_assert(sizeof(CompactConfig) == 64, "Expected two 32-byte blocks");
static_assert(MaxRows <= 255 && MaxCols <= 65535 && Hidden <= 65535 && Rank <= 65535 && 64 * Dim <= 65535,
              "Packed field capacity exceeded");

#ifndef MLAPO_DEVICE_CONFIG
inline CompactConfig PackConfig(const MlaPreprocessDsv41TilingData &cfg)
{
    const auto &t = cfg.tiling;
    const uint32_t flags = cfg.joint | (cfg.quant << 1) | (cfg.nz << 2) | (cfg.bf16Scale << 3) | (cfg.returnKv << 4) |
                           (t.preloadQbInput << 5) | (t.pingPong << 6) | (t.nzFirst << 7);
    const uint32_t sizes = t.tileRows | (t.firstRows << 8) | (t.firstHeads << 16) | (t.batchHeads << 24);
    auto projection = [](Projection p) { return p.span | (p.kL1 << 16); };
    return {cfg.rows,         cfg.heads,        cfg.blocks,       cfg.cacheRows,   cfg.eps,   flags,
            projection(t.qa), projection(t.kv), projection(t.qb), sizes,           t.kvFirst, t.kvOffset,
            t.quantOffset,    t.scaleOffset,    t.accOffset,      t.workspaceBytes};
}
#endif

#ifdef MLAPO_DEVICE_CONFIG
__aicore__
#endif
    inline MlaPreprocessDsv41TilingData
    UnpackConfig(const CompactConfig &c)
{
    const uint32_t f = c.flags;
    const uint32_t s = c.sizes;
    return {c.rows,
            c.heads,
            c.blocks,
            c.cacheRows,
            c.eps,
            f & 1U,
            (f >> 1) & 1U,
            (f >> 2) & 1U,
            (f >> 3) & 1U,
            (f >> 4) & 1U,
            {s & 255U,
             {c.qa & 65535U, c.qa >> 16},
             {c.kv & 65535U, c.kv >> 16},
             {c.qb & 65535U, c.qb >> 16},
             c.kvFirst,
             c.kvOffset,
             c.quantOffset,
             c.scaleOffset,
             c.accOffset,
             c.workspaceBytes,
             (s >> 8) & 255U,
             (s >> 16) & 255U,
             s >> 24,
             (f >> 5) & 1U,
             (f >> 6) & 1U,
             (f >> 7) & 1U}};
}
}  // namespace Dsv41
