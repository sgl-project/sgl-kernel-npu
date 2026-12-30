sgl_register_operator(
    ID packed_kv_rmsnorm_rope_cache
    EXECUTION_UNIT AICORE
    CANN_OP_TYPE SglPackedKvRmsnormRopeCache
    TORCH_ADAPTER torch_adapter.cpp
    SUPPORTED_ARCHS 3510
    OPDEF_SOURCES op_host/packed_kv_rmsnorm_rope_cache.cpp
    INFER_SOURCES op_host/packed_kv_rmsnorm_rope_cache.cpp
    TILING_SOURCES op_host/packed_kv_rmsnorm_rope_cache.cpp
    KERNEL_SOURCES op_kernel/packed_kv_rmsnorm_rope_cache.cpp
    KERNEL_COMPILE_OPTIONS -Wno-deprecated-declarations
)
