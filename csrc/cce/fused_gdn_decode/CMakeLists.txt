# Direct-launch CCE 5-in-1 fused GDN decode + gated RMSNorm superkernel for Ascend 950 (3510) & 910C/910B (2201)
sgl_register_operator(
    ID cce_fused_gdn_decode
    EXECUTION_UNIT CCE
    SUPPORTED_ARCHS 2201 3510
    TORCH_ADAPTER torch_adapter.cpp
)
sgl_register_cce_kernel(
    ID cce_fused_gdn_decode
    ARCH 3510
    VARIANT default
    SOURCE op_kernel/fused_gdn_decode.cce
)
sgl_register_cce_kernel(
    ID cce_fused_gdn_decode
    ARCH 2201
    VARIANT default
    SOURCE op_kernel/fused_gdn_decode_arch22.cce
)
