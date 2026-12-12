set(MEGA_MOE_COMMON_INCLUDES
    compat
    op_kernel/arch22
    op_host/op_tiling/arch22
    deps/common/utils
    deps/common/op_kernel
    deps/3rd
)

# CANN 9.2 keeps internal host headers (err_mgr.h in pkg_inc/base, log/log.h in
# include/toolchain, op_const_def.h in pkg_inc, hccl/hcom.h in
# include/experiment/hccl/external) outside the default npu_op_library paths.
set(MEGA_MOE_CANN_HOST_INCLUDES)
foreach(prefix IN ITEMS "$ENV{ASCEND_HOME_PATH}" "$ENV{ASCEND_HOME_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux")
    foreach(suffix IN ITEMS
            include
            include/toolchain
            include/experiment/hccl/external
            pkg_inc
            pkg_inc/base
            compiler/tikcpp/tikcfw)
        if(IS_DIRECTORY "${prefix}/${suffix}")
            list(APPEND MEGA_MOE_CANN_HOST_INCLUDES "${prefix}/${suffix}")
        endif()
    endforeach()
endforeach()
list(APPEND MEGA_MOE_COMMON_INCLUDES ${MEGA_MOE_CANN_HOST_INCLUDES})

sgl_register_operator(
    ID mega_moe_arch22
    EXECUTION_UNIT AICORE
    CANN_OP_TYPE SglMegaMoe
    SUPPORTED_ARCHS 2201
    OPDEF_SOURCES op_host/mega_moe_def.cpp
    INFER_SOURCES op_host/mega_moe_infershape.cpp
    INFER_INCLUDE_DIRECTORIES ${MEGA_MOE_COMMON_INCLUDES}
    TILING_SOURCES
        op_host/op_tiling/arch22/mega_moe_tiling_arch22.cpp
        op_host/op_tiling/arch22/mega_moe_dedup_layout.cpp
        compat/mc2_hcom_buffer.cpp
    TILING_INCLUDE_DIRECTORIES ${MEGA_MOE_COMMON_INCLUDES}
    KERNEL_SOURCES op_kernel/arch22/mega_moe.cpp
    KERNEL_INCLUDE_DIRECTORIES
        op_kernel/arch22
        deps/common/op_kernel
        deps/common/utils
        ${CMAKE_CURRENT_LIST_DIR}/../../../third_party/catlass/include
    KERNEL_COMPILE_DEFINITIONS CATLASS_ARCH=2201
    KERNEL_COMPILE_OPTIONS --cce-auto-sync=on
    TORCH_ADAPTER torch_adapter.cpp
)
