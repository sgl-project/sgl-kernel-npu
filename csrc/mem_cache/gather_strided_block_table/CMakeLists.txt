sgl_register_operator(
    ID gather_strided_block_table
    EXECUTION_UNIT AICORE
    CANN_OP_TYPE SglGatherStridedBlockTable
    TORCH_ADAPTER torch_adapter.cpp
    SUPPORTED_ARCHS 2201
    OPDEF_SOURCES op_host/gather_strided_block_table.cpp
    INFER_SOURCES op_host/gather_strided_block_table.cpp
    TILING_SOURCES op_host/gather_strided_block_table.cpp
    KERNEL_SOURCES op_kernel/gather_strided_block_table.cpp
)
