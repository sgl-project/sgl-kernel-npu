# Direct-launch CCE MoE epilogue & 64-AIV SwiGLU kernels for Ascend 950 (arch 3510)
sgl_register_operator(
    ID cce_moe_epilogue
    EXECUTION_UNIT CCE
    SUPPORTED_ARCHS 3510
    TORCH_ADAPTER torch_adapter.cpp
)
sgl_register_cce_kernel(
    ID cce_moe_epilogue
    ARCH 3510
    VARIANT default
    SOURCE op_kernel/moe_epilogue.cce
)
