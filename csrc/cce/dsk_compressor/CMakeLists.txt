sgl_register_operator(
    ID cce_dsk_compressor
    EXECUTION_UNIT CCE
    SUPPORTED_ARCHS 3510
    TORCH_ADAPTER torch_adapter.cpp
)
sgl_register_cce_kernel(
    ID cce_dsk_compressor
    ARCH 3510
    VARIANT default
    SOURCE op_kernel/dsk_compressor.cce
)
