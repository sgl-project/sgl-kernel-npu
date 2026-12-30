sgl_register_operator(
    ID mla_preprocess_dsv41
    EXECUTION_UNIT AICORE
    CANN_OP_TYPE SglMlaPreprocessDsv41
    TORCH_ADAPTER torch_adapter.cpp
    SUPPORTED_ARCHS 2201
    OPDEF_SOURCES op_host/mla_preprocess_dsv41_def.cpp
    INFER_SOURCES op_host/mla_preprocess_dsv41_infer.cpp
    TILING_SOURCES op_host/mla_preprocess_dsv41_tiling.cpp
    KERNEL_SOURCES op_kernel/mla_preprocess_dsv41.cpp
)
