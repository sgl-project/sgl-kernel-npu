// Licensed under the CANN Open Software License Agreement Version 2.0.
#pragma once
#include "kernel_operator.h"

namespace NpuArch::Gemm::Block {
// A compact command encodes a 28-bit source, 8-bit destination, run-1,
// repeat count-1, source stride, and a 4-bit destination gap in units of 4.
// Validate both ends before issuing a copy. K caches the checked command for V.
__aicore__ inline uint64_t CheckedCommand(uint64_t cmd, uint32_t capacity, uint32_t tile)
{
    const uint32_t slot = cmd & 0x0fffffff;
    const uint32_t token = (cmd >> 28) & 255;
    const uint32_t run = ((cmd >> 36) & 255) + 1;
    const uint32_t repeats = (cmd >> 44) & 255;
    const uint32_t stride = (cmd >> 52) & 255;
    const uint32_t gap = (cmd >> 60) * 4;
    if (slot + repeats * stride + run > capacity || token + repeats * (run + gap) + run > tile || stride > 127)
        return 0;
    return cmd;
}

__aicore__ inline uint64_t RawSlotCommand(AscendC::GlobalTensor<uint64_t> slots, uint32_t i, uint32_t capacity)
{
    const auto pair = slots.GetValue(i / 2);
    const uint32_t slot = pair >> (32 * (i % 2));
    return (slot < capacity ? slot : 0) | (static_cast<uint64_t>(i) << 28);
}
}  // namespace NpuArch::Gemm::Block
