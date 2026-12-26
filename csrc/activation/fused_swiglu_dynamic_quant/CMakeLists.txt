sgl_register_operator(
    ID fused_swiglu_dynamic_quant
    EXECUTION_UNIT AICORE
    CANN_OP_TYPE SglFusedSwigluDynamicQuant
    TORCH_ADAPTER torch_adapter.cpp
    SUPPORTED_ARCHS 2201
    OPDEF_SOURCES op_host/fused_swiglu_dynamic_quant.cpp
    INFER_SOURCES op_host/fused_swiglu_dynamic_quant.cpp
    TILING_SOURCES op_host/fused_swiglu_dynamic_quant.cpp
    KERNEL_SOURCES op_kernel/fused_swiglu_dynamic_quant.cpp
)
