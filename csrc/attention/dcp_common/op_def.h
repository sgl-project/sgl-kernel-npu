#pragma once

#include "register/op_def_registry.h"
#include "sgl_operator_config.h"

namespace ops {
inline void DcpTensor(OpParamDef &port, std::vector<ge::DataType> types)
{
    const std::vector<ge::Format> formats(types.size(), ge::FORMAT_ND);
    port.ParamType(REQUIRED).DataType(types).Format(formats).UnknownShapeFormat(formats);
}
}  // namespace ops
