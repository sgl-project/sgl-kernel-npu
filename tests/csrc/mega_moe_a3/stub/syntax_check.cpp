// Syntax-only check of the mega_moe_a3 device sources against the host stub.
#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "mega_moe_a3_tiling_data.h"

#define REGISTER_TILING_DEFAULT(T)
#define GET_TILING_DATA_WITH_STRUCT(T, name, ptr)                              \
  T name {}
#define KERNEL_TASK_TYPE_DEFAULT(x)
inline GM_ADDR GetUserWorkspace(GM_ADDR ws) { return ws; }

#include "mega_moe_a3.cpp"
#include "mega_moe_a3_kernel.h"

int main() { return 0; }
