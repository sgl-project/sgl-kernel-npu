sgl_register_operator(
    ID cce_kda_target_verify
    EXECUTION_UNIT CCE
    SUPPORTED_ARCHS 3510
    TORCH_ADAPTER torch_adapter.cpp
)
sgl_register_cce_kernel(
    ID cce_kda_target_verify
    ARCH 3510
    VARIANT default
    SOURCE op_kernel/kda_target_verify.cce
)
