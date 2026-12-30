sgl_register_operator(
    ID packed_mla_decode
    EXECUTION_UNIT AICORE
    CANN_OP_TYPE SglPackedMlaDecode
    TORCH_ADAPTER torch_adapter.cpp
    SUPPORTED_ARCHS 3510
    OPDEF_SOURCES op_host/packed_mla_decode_def.cpp
    INFER_SOURCES op_host/packed_mla_decode_infer.cpp
    TILING_SOURCES op_host/packed_mla_decode_tiling.cpp op_host/packed_mla_split.cpp
    KERNEL_SOURCES op_kernel/packed_mla_decode.cpp
    KERNEL_INCLUDE_DIRECTORIES op_kernel
    KERNEL_COMPILE_DEFINITIONS ASCENDC_DUMP=0
    KERNEL_COMPILE_OPTIONS
        --cce-auto-sync=off
        -Wno-deprecated-declarations
        -mllvm
        -cce-vf-remove-membar=false
        -mllvm
        -cce-aicore-hoist-movemask=false
)
