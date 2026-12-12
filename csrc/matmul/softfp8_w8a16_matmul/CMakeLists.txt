# Soft-FP8 W8A16 blockwise-scaled matmul for Ascend A2/A3 (arch22, 2201).
sgl_register_operator(
    ID softfp8_w8a16_matmul
    EXECUTION_UNIT AICORE
    CANN_OP_TYPE SglSoftfp8W8a16Matmul
    TORCH_ADAPTER torch_adapter.cpp
    SUPPORTED_ARCHS 2201
    OPDEF_SOURCES op_host/softfp8_w8a16_matmul.cpp
    INFER_SOURCES op_host/softfp8_w8a16_matmul.cpp
    TILING_SOURCES op_host/softfp8_w8a16_matmul.cpp
    KERNEL_SOURCES op_kernel/softfp8_w8a16_matmul_kernel.cpp
    KERNEL_INCLUDE_DIRECTORIES op_kernel ../common/softfp8 ../../../third_party/catlass/include
)
