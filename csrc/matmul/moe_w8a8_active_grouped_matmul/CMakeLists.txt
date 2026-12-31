sgl_register_operator(
    ID moe_w8a8_active_grouped_matmul
    EXECUTION_UNIT AICORE
    CANN_OP_TYPE SglMoeW8a8ActiveGroupedMatmul
    SUPPORTED_ARCHS 2201
    OPDEF_SOURCES op_host/moe_w8a8_active_grouped_matmul.cpp
    INFER_SOURCES op_host/moe_w8a8_active_grouped_matmul.cpp
    TILING_SOURCES op_host/moe_w8a8_active_grouped_matmul.cpp
    TORCH_ADAPTER torch_adapter.cpp
    KERNEL_SOURCES op_kernel/moe_w8a8_active_grouped_matmul.cpp
    KERNEL_INCLUDE_DIRECTORIES op_kernel ../../../third_party/catlass/include
    KERNEL_COMPILE_OPTIONS "-Wno-deprecated-declarations"
)
