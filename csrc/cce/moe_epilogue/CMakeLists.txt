# Direct-launch CCE MoE epilogue & multi-AIV SwiGLU kernels for Ascend 950 (3510) and 910C/910B (2201)
sgl_register_operator(
    ID cce_moe_epilogue
    EXECUTION_UNIT CCE
    SUPPORTED_ARCHS 2201 3510
    TORCH_ADAPTER torch_adapter.cpp
)
sgl_register_cce_kernel(
    ID cce_moe_epilogue
    ARCH 3510
    VARIANT default
    SOURCE op_kernel/moe_epilogue.cce
)
sgl_register_cce_kernel(
    ID cce_moe_epilogue
    ARCH 2201
    VARIANT default
    SOURCE op_kernel/moe_epilogue_arch22.cce
)
