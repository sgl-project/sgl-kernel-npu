#pragma once
#include <cstdint>
#include <c_api/asc_simd.h>

namespace deep_gemm::mega_moe {

// Shared with the CPU test. The next logical row must belong to this same
// peer and to the same M tile; the caller must separately check arrival.
__aicore__ constexpr bool dispatch_pair_room(uint32_t row, uint32_t valid_m, uint32_t row_stride, uint32_t stage,
                                             uint32_t stages)
{
    return row < valid_m && valid_m - row > row_stride && stage + 1 < stages;
}

__aicore__ constexpr bool dispatch_pair_same_peer(uint32_t next, uint32_t peer_begin, uint32_t peer_end)
{
    return peer_begin <= next && next < peer_end;
}

// Only use positive 2D strides up to the existing destination row stride.
// Reversed, duplicate and widely separated source rows keep the old path.
__aicore__ constexpr uint32_t dispatch_pair_stride(uint32_t first, uint32_t second, uint32_t row_stride)
{
    return second > first && second - first <= row_stride ? second - first : 0;
}

}  // namespace deep_gemm::mega_moe
