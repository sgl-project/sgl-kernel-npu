// SPDX-License-Identifier: Apache-2.0
// Adapted from vllm-ascend (c3d9d04a7), csrc/attention/o_proj_allreduce/op_kernel/o_proj_allreduce.h.
#pragma once

#include <cstdint>

namespace OProj {
// Per-launch metadata only. The communication window persists across launches.
struct TilingData {
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t rank;
    uint32_t rounds;
    uint32_t tileBytes;
};
static_assert(sizeof(TilingData) == 6 * sizeof(uint32_t));

constexpr uint32_t kMaxM = 8;
constexpr uint32_t kMaxK = 2048;
constexpr uint32_t kTileN = 256;
constexpr uint32_t kMaxTiles = 24;
constexpr uint32_t kLanes = 2;
constexpr uint32_t kColumns = kTileN / kLanes;
constexpr uint32_t kCacheLine = 64;
constexpr uint32_t kMaxWorld = 16;

// The header maps TP rank IDs to the local addresses of peer workspaces.
// Each tile has a private INT8 activation, INT32 dot products and two epochs.
// Each (round, AIV) then has its own inbox, ready flag and acknowledgement.
constexpr uint32_t kHeaderBytes = 512;
static_assert(kMaxWorld * sizeof(uint64_t) <= kHeaderBytes);
constexpr uint32_t kAccumOffset = kMaxM * kMaxK;
constexpr uint32_t kEpochOffset = kAccumOffset + kMaxM * kTileN * sizeof(int32_t);
constexpr uint32_t kScratchBytes = kEpochOffset + 512;
constexpr uint32_t kReadyOffset = kMaxM * kColumns * sizeof(uint16_t);
constexpr uint32_t kAckOffset = kReadyOffset + kCacheLine;
constexpr uint32_t kSlotBytes = kAckOffset + kCacheLine;
static_assert(kSlotBytes % kCacheLine == 0);

constexpr bool IsValidTpGroup(int64_t rank, int64_t world)
{
    return world >= 2 && world <= kMaxWorld && (world & (world - 1)) == 0 && rank >= 0 && rank < world;
}

constexpr uint32_t Rounds(uint32_t world)
{
    uint32_t rounds = 0;
    while (world > 1) {
        world >>= 1;
        ++rounds;
    }
    return rounds;
}

constexpr uint32_t TileBytes(uint32_t world)
{
    return kScratchBytes + Rounds(world) * kLanes * kSlotBytes;
}
}  // namespace OProj

constexpr uint32_t o_proj_workspace_size(uint32_t world)
{
    return OProj::kHeaderBytes + OProj::kMaxTiles * OProj::TileBytes(world);
}
