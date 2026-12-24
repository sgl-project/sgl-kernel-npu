# SPDX-License-Identifier: Apache-2.0
sgl_register_operator(
    ID o_proj_allreduce
    EXECUTION_UNIT AICORE
    CANN_OP_TYPE SglOprojAllreduce
    SUPPORTED_ARCHS 2201
    TORCH_ADAPTER torch_adapter.cpp
    OPDEF_SOURCES op_host/o_proj_allreduce.cpp
    INFER_SOURCES op_host/o_proj_allreduce.cpp
    TILING_SOURCES op_host/o_proj_allreduce.cpp
    KERNEL_SOURCES op_kernel/o_proj_allreduce.cpp
)

# Only the Torch adapter owns the persistent HCCL context. The SDK's inline
# channel initializers call memset_s, while HCOMM itself is loaded on demand.
function(sgl_add_o_proj_context)
    if(TARGET sgl_kernel_npu AND "o_proj_allreduce" IN_LIST cann_operators)
        set(context "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/op_host/hccl_context.cpp")
        target_sources(sgl_kernel_npu PRIVATE "${context}")
        # Keep hccl/hccl.h and hccl_comm.h from the same SDK ahead of torch_npu's bundled headers.
        set_property(SOURCE "${context}" APPEND PROPERTY INCLUDE_DIRECTORIES
            "${sdk}/include" "${sdk}/include/hccl" "${sdk}/include/hcomm")
        find_library(SGL_O_PROJ_SECUREC c_sec PATHS "${sdk}/lib64" NO_DEFAULT_PATH REQUIRED)
        target_link_libraries(sgl_kernel_npu PRIVATE "${SGL_O_PROJ_SECUREC}")
    endif()
endfunction()
cmake_language(DEFER DIRECTORY "${CMAKE_SOURCE_DIR}" CALL sgl_add_o_proj_context)
