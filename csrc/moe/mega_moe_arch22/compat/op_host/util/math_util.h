// SPDX-License-Identifier: Apache-2.0
// Self-contained replacement for ops-base's private op_host/util/math_util.h.
// Provides the host-side ops::CeilDiv / ops::CeilAlign helpers used by
// mega_moe_tiling_arch22.cpp without pulling in the unshipped ops-base package.

#pragma once

#include <type_traits>

namespace ops {
template <typename T, typename U>
inline auto CeilDiv(T a, U b)
{
    using R = std::common_type_t<T, U>;
    const R divisor = static_cast<R>(b);
    return divisor == 0 ? static_cast<R>(a) : (static_cast<R>(a) + divisor - 1) / divisor;
}

template <typename T, typename U>
inline auto CeilAlign(T a, U b)
{
    using R = std::common_type_t<T, U>;
    const R align = static_cast<R>(b);
    return align == 0 ? static_cast<R>(a) : (static_cast<R>(a) + align - 1) / align * align;
}
}  // namespace ops
