#pragma once

#include <stdint.h>

namespace Dsv41 {
constexpr uint32_t Hidden = 5120;
constexpr uint32_t Rank = 1280;
constexpr uint32_t Dim = 512;
constexpr uint32_t Rope = 64;
constexpr uint32_t MaxRows = 128;
constexpr uint32_t MaxCols = 128;
constexpr uint32_t VectorBytes = 32 * 1024;
constexpr uint32_t L1PanelBytes = 128 * 1024;
constexpr uint32_t ScaleStride = 8;           // one DMA block per activation scale
constexpr uint32_t MinStageWorkers = 2 * 20;  // 20 or 24 AIC groups, two AIVs each
constexpr uint32_t RowCapacity = (MaxRows + MinStageWorkers - 1) / MinStageWorkers + 1;

struct Projection {
    uint32_t span;  // columns per core, split into at most MaxCols per MMAD
    uint32_t kL1;
};

struct Tiling {
    uint32_t tileRows;
    Projection qa, kv, qb;
    uint32_t kvFirst;
    uint32_t kvOffset, quantOffset, scaleOffset, accOffset;
    uint32_t workspaceBytes;
    uint32_t firstRows;
    uint32_t firstHeads;  // zero selects the compatible single-stage path
    uint32_t batchHeads;
    uint32_t preloadQbInput;
    uint32_t pingPong;
    uint32_t nzFirst;
};

struct MlaPreprocessDsv41TilingData {
    uint32_t rows;
    uint32_t heads;
    uint32_t blocks;
    uint32_t cacheRows;
    float eps;
    uint32_t joint;
    uint32_t quant;
    uint32_t nz;
    uint32_t bf16Scale;
    uint32_t returnKv;
    Tiling tiling;
};
}  // namespace Dsv41
