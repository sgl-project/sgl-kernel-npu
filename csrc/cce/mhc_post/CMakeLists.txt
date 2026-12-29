sgl_register_operator(
    ID cce_mhc_post
    EXECUTION_UNIT CCE
    SUPPORTED_ARCHS 2201 3510
    TORCH_ADAPTER torch_adapter.cpp
)
sgl_register_cce_kernel(
    ID cce_mhc_post
    ARCH 3510
    VARIANT default
    SOURCE op_kernel/mhc_post.cce
)
sgl_register_cce_kernel(
    ID cce_mhc_post
    ARCH 2201
    VARIANT default
    SOURCE op_kernel/mhc_post_arch22.cce
)
