sgl_register_operator(
    ID fused_gdn_rmsnorm_gated_quant
    EXECUTION_UNIT AICORE
    CANN_OP_TYPE SglFusedGdnRmsnormGatedQuant
    TORCH_ADAPTER torch_adapter.cpp
    SUPPORTED_ARCHS 2201
    OPDEF_SOURCES op_host/fused_gdn_rmsnorm_gated_quant.cpp
    INFER_SOURCES op_host/fused_gdn_rmsnorm_gated_quant.cpp
    TILING_SOURCES op_host/fused_gdn_rmsnorm_gated_quant.cpp
    KERNEL_SOURCES op_kernel/fused_gdn_rmsnorm_gated_quant.cpp
)
