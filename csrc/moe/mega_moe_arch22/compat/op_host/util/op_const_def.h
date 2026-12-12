// SPDX-License-Identifier: Apache-2.0
// Self-contained replacement for ops-base's private op_host/util/op_const_def.h.
// arch22 MegaMoE only uses Ops::Base::ToString for ge::DataType, ge::Format and
// gert::Shape in diagnostic messages. Implement them inline on top of CANN's
// public ge::TypeUtils so host builds neither require the unshipped ops-base
// headers nor link against libopbase_util.

#pragma once

#include <cstddef>
#include <string>

#include "exe_graph/runtime/storage_shape.h"
#include "graph/types.h"
#include "graph/utils/type_utils.h"
#include "op_host/util/math_util.h"

namespace Ops {
namespace Base {
inline std::string ToString(ge::DataType dataType)
{
    const char *str = ge::TypeUtils::DataTypeToAscendString(dataType).GetString();
    return str != nullptr ? std::string(str) : std::string("DT_UNDEFINED");
}

inline std::string ToString(ge::Format format)
{
    const char *str = ge::TypeUtils::FormatToAscendString(format).GetString();
    return str != nullptr ? std::string(str) : std::string("FORMAT_ND");
}

inline std::string ToString(const gert::Shape &shape)
{
    std::string result = "[";
    const size_t dimNum = shape.GetDimNum();
    for (size_t i = 0; i < dimNum; ++i) {
        if (i > 0) {
            result += ", ";
        }
        result += std::to_string(shape.GetDim(i));
    }
    result += "]";
    return result;
}

inline std::string ToString(const ge::Shape &shape)
{
    std::string result = "[";
    const size_t dimNum = shape.GetDimNum();
    for (size_t i = 0; i < dimNum; ++i) {
        if (i > 0) {
            result += ", ";
        }
        result += std::to_string(shape.GetDim(i));
    }
    result += "]";
    return result;
}
}  // namespace Base
}  // namespace Ops
