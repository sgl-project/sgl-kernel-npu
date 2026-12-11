sgl_register_operator(
    ID mega_moe_a3
    EXECUTION_UNIT AICORE
    CANN_OP_TYPE SglMegaMoeA3
    TORCH_ADAPTER torch_adapter.cpp
    SUPPORTED_ARCHS 2201
    OPDEF_SOURCES op_host/mega_moe_a3.cpp
    INFER_SOURCES op_host/mega_moe_a3.cpp
    TILING_SOURCES op_host/mega_moe_a3.cpp
    KERNEL_SOURCES op_kernel/mega_moe_a3.cpp
    KERNEL_COMPILE_OPTIONS --cce-auto-sync=off -Wno-deprecated-declarations
)
