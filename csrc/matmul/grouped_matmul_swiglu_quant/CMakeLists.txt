sgl_register_operator(
    ID grouped_matmul_swiglu_quant
    EXECUTION_UNIT AICORE
    CANN_OP_TYPE SglGroupedMatmulSwigluQuant
    SUPPORTED_ARCHS 2201
    OPDEF_SOURCES op_host/sgl_grouped_matmul_swiglu_quant_def.cpp
    INFER_SOURCES op_host/sgl_grouped_matmul_swiglu_quant_infershape.cpp
    TILING_SOURCES op_host/sgl_grouped_matmul_swiglu_quant_tiling.cpp
    KERNEL_SOURCES op_kernel/sgl_grouped_matmul_swiglu_quant.cpp
    KERNEL_COMPILE_OPTIONS --cce-auto-sync=off -Wno-deprecated-declarations
    TORCH_ADAPTER torch_adapter.cpp
)
