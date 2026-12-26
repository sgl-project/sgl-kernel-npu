# The Torch target is created in the root directory of the adapter build.
# Only QSFA needs the architecture to select split Q/RoPE on arch35.
set_property(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/torch_adapter.cpp"
    DIRECTORY "${CMAKE_SOURCE_DIR}" APPEND PROPERTY COMPILE_DEFINITIONS
    "SGL_ARCH_VERSION=${SGL_ARCH_VERSION}")

sgl_register_operator(
    ID kv_quant_sparse_flash_attention
    EXECUTION_UNIT AICORE
    CANN_OP_TYPE SglKvQuantSparseFlashAttention
    TORCH_ADAPTER torch_adapter.cpp
    SUPPORTED_ARCHS 2201 3510
    OPDEF_SOURCES op_host/sgl_kv_quant_sparse_flash_attention_def.cpp
    INFER_SOURCES op_host/sgl_kv_quant_sparse_flash_attention_infershape.cpp
    TILING_SOURCES op_host/sgl_kv_quant_sparse_flash_attention_tiling.cpp
    KERNEL_SOURCES op_kernel/sgl_kv_quant_sparse_flash_attention.cpp
    KERNEL_INCLUDE_DIRECTORIES op_kernel ../sparse_flash_attention/op_kernel
        ../sparse_flash_attention/op_kernel/common ../../utils/kernel
    KERNEL_COMPILE_DEFINITIONS ASCENDC_DUMP=0
    KERNEL_COMPILE_OPTIONS
        --cce-auto-sync=off
        -Wno-deprecated-declarations
        -mllvm
        -cce-vf-remove-membar=false
        -mllvm
        -cce-aicore-hoist-movemask=false
)
