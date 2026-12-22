# Direct-launch CCE 5-in-1 fused GDN decode + gated RMSNorm superkernel for Ascend 950 (arch 3510)
sgl_register_operator(
    ID cce_fused_gdn_decode
    EXECUTION_UNIT CCE
    SUPPORTED_ARCHS 3510
    TORCH_ADAPTER torch_adapter.cpp
)
sgl_register_cce_kernel(
    ID cce_fused_gdn_decode
    ARCH 3510
    VARIANT default
    SOURCE op_kernel/fused_gdn_decode.cce
)
