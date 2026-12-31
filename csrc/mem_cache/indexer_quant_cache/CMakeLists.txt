sgl_register_operator(
    ID indexer_quant_cache_packed
    EXECUTION_UNIT AICORE
    CANN_OP_TYPE SglIndexerQuantCachePacked
    TORCH_ADAPTER torch_adapter.cpp
    SUPPORTED_ARCHS 2201 3510
    OPDEF_SOURCES op_host/indexer_quant_cache_packed.cpp
    INFER_SOURCES op_host/indexer_quant_cache_packed.cpp
    TILING_SOURCES op_host/indexer_quant_cache_packed.cpp
    KERNEL_SOURCES op_kernel/indexer_quant_cache_packed.cpp
)
