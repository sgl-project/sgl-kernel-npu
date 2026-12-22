# Direct-launch CCE operator for Ascend 950 (arch 3510) and Ascend 910C/910B (arch 2201):
# fused block-16 FP4 fake quantization with per-block E4M3FN scales for QSA compressed KV.
sgl_register_operator(
    ID cce_kv_fp4_fake_quant
    EXECUTION_UNIT CCE
    SUPPORTED_ARCHS 2201 3510
    TORCH_ADAPTER torch_adapter.cpp
)
sgl_register_cce_kernel(
    ID cce_kv_fp4_fake_quant
    ARCH 3510
    VARIANT default
    SOURCE op_kernel/kv_fp4_fake_quant.cce
)
sgl_register_cce_kernel(
    ID cce_kv_fp4_fake_quant
    ARCH 2201
    VARIANT default
    SOURCE op_kernel/kv_fp4_fake_quant_arch22.cce
)
