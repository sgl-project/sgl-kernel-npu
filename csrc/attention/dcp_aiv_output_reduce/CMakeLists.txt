sgl_register_operator(
    ID dcp_aiv_output_reduce
    EXECUTION_UNIT AICORE
    CANN_OP_TYPE SglDcpAivOutputReduce
    SUPPORTED_ARCHS 2201
    TORCH_ADAPTER torch_adapter.cpp
    OPDEF_SOURCES op_host/dcp_aiv_output_reduce.cpp
    INFER_SOURCES op_host/dcp_aiv_output_reduce.cpp
    TILING_SOURCES op_host/dcp_aiv_output_reduce.cpp
    KERNEL_SOURCES op_kernel/dcp_aiv_output_reduce.cpp
    KERNEL_INCLUDE_DIRECTORIES ../dcp_aiv_common ../../deepep/ops/op_kernel
)
