#pragma once

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(LongcatRestoreWindowsTilingData)
TILING_DATA_FIELD_DEF(uint32_t, rows);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(SglLongcatRestoreWindows, LongcatRestoreWindowsTilingData)
}  // namespace optiling
