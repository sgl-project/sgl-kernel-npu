/**
 * Copyright (c) 2026. Licensed under the Apache License, Version 2.0.
 *
 * \file mega_moe_a3_tiling_data.h
 * \brief Plain tiling-data struct shared by host and kernel of mega_moe_a3.
 *
 * The host memcpy's one packed POD to the device; the kernel copies it out
 * field by field. Every field is fixed-width so the layout is identical on
 * both sides.
 *
 * Window and workspace byte offsets are computed by the host with the pure
 * functions in mega_moe_a3_layout.h, so the kernel only adds offsets.
 */

#ifndef SGL_MEGA_MOE_A3_TILING_DATA_H
#define SGL_MEGA_MOE_A3_TILING_DATA_H

#include <cstdint>
#include "kernel_tiling/kernel_tiling.h"

namespace optiling {

// Activation codes shared by the host tiling, the kernel and the Python wrapper.
constexpr int32_t MEGA_MOE_A3_ACT_SWIGLU = 0;        // silu(gate) * up
constexpr int32_t MEGA_MOE_A3_ACT_SWIGLU_CLAMP = 1;  // silu(min(gate, c)) * clip(up, -c, c)
constexpr int32_t MEGA_MOE_A3_ACT_SWIGLU_STEP = 2;   // min(silu(gate), c) * clip(up, -c, c)
constexpr int32_t MEGA_MOE_A3_ACT_SWIGLU_OAI = 3;    // gate * sigmoid(alpha * gate) * (up + beta)
constexpr int32_t MEGA_MOE_A3_ACT_SITU = 4;          // beta * tanh(gate / beta) * sigmoid(gate) * L(up)

constexpr int32_t MEGA_MOE_A3_TILE_M = 128;  // rows of one expert M-tile (one L0C M block)
constexpr int32_t MEGA_MOE_A3_TILE_N = 256;  // weight columns streamed by one Matmul call
constexpr int32_t MEGA_MOE_A3_TILE_K = 128;  // cube K step for int8

constexpr int32_t MEGA_MOE_A3_MAX_AIV = 128;  // workspace is sized for at most 64 cube cores

#pragma pack(push, 8)
struct MegaMoeA3TilingData {
    // ---- geometry ----
    int32_t cap;           // padded token rows of x on every rank
    int32_t hidden;        // H
    int32_t inter;         // I (single-expert FFN intermediate size)
    int32_t topk;          // K
    int32_t localExperts;  // E, experts owned by this rank
    int32_t epSize;        // P
    int32_t numExperts;    // E * P
    int32_t hasMask;       // x_active_mask is present
    int32_t activation;    // MEGA_MOE_A3_ACT_*
    int32_t rowBatch;      // received rows processed by one pass of the pipeline
    int32_t timing;        // 1: record phase cycles into the workspace
    int32_t reserved0;
    float clamp;           // clamp limit c; 0 disables clamping
    float alpha;           // swigluoai alpha / situ beta
    float beta;            // swigluoai beta / situ linear_beta (0 disables the up transform)
    float reserved1;

    // ---- symmetric window layout (bytes, relative to epHcclBuffer_[rank]) ----
    int64_t winSize;
    int64_t maxRecvRows;
    int64_t offA;       // int8 [maxRecvRows, H], dispatched tokens in expert-major order
    int64_t offScaleA;  // float[maxRecvRows], dequant scale of each received row
    int64_t offMetaA;   // int32[maxRecvRows], (token * K + k) index of each received row
    int64_t offD;       // bf16 [cap * K, H], expert outputs destined to this rank
    int64_t offCounts;  // int32 [P, E * P], per-source token counts
    int64_t offFlags;   // cntFlags at +0, aFlags at +512, dFlags at +1024 (int64[P] epoch tags)

    // ---- user workspace layout (bytes) ----
    int64_t wsPart;    // int32 [nAiv][E * P], per-core partial counts
    int64_t wsCounts;  // int32 [P][E], counts of this rank's local experts
    int64_t wsEpoch;   // int32
    int64_t wsTime;    // int64 [16][128] phase cycles
    int64_t wsC1;      // int32 [rowBatch, 2I]
    int64_t wsAct;     // bf16 [rowBatch, I]
    int64_t wsA2;      // int8 [rowBatch, I]
    int64_t wsS2;      // float [rowBatch]
    int64_t wsC2;      // int32 [rowBatch, H]
    int64_t wsY;       // bf16 [rowBatch, H]

    // ---- Matmul tiling produced by matmul_tiling::MatmulApiTiling ----
    AscendC::tiling::TCubeTiling mm;
};
#pragma pack(pop)

}  // namespace optiling

#endif  // SGL_MEGA_MOE_A3_TILING_DATA_H
