sgl_register_operator(
    ID fused_linear_replayssm_decode
    EXECUTION_UNIT AICORE
    CANN_OP_TYPE SglFusedLinearReplayssmDecode
    TORCH_ADAPTER torch_adapter.cpp
    SUPPORTED_ARCHS 2201 3510
    OPDEF_SOURCES op_host/op_def.cpp
    INFER_SOURCES op_host/op_def.cpp
)
sgl_register_operator_variant(
    ID fused_linear_replayssm_decode ARCH 2201
    TILING_SOURCES op_host/tiling_arch22.cpp
    KERNEL_SOURCES op_kernel/kernel_arch22.cpp
    KERNEL_INCLUDE_DIRECTORIES . op_kernel op_kernel/arch22
)
sgl_register_operator_variant(
    ID fused_linear_replayssm_decode ARCH 3510
    TILING_SOURCES op_host/tiling_arch35.cpp
    KERNEL_SOURCES op_kernel/kernel_arch35.cpp
    KERNEL_INCLUDE_DIRECTORIES . op_kernel op_kernel/arch35
)
