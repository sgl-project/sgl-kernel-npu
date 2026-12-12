# compat/ stays first so self-contained replacements for unshipped ops-base
# headers (log/log.h, op_host/util/op_const_def.h) are used consistently and
# never mix with partial toolkit copies that would require libopbase_util/dlog.
set(MEGA_MOE_COMMON_INCLUDES
    compat
    op_kernel/arch22
    op_host/op_tiling/arch22
    deps/common/utils
    deps/common/op_kernel
    deps/3rd
)

# CANN 9.x installs host headers across both the toolkit root and its
# <arch>-linux subdirectory (asc/include/tiling, pkg_inc/base, op_common, ...).
set(MEGA_MOE_CANN_ROOTS)
foreach(root IN ITEMS "$ENV{ASCEND_HOME_PATH}" "${ASCEND_CANN_PACKAGE_PATH}" "$ENV{ASCEND_TOOLKIT_HOME}")
    if(IS_DIRECTORY "${root}")
        list(APPEND MEGA_MOE_CANN_ROOTS "${root}")
        file(GLOB arch_roots LIST_DIRECTORIES true "${root}/*-linux")
        foreach(arch_root IN LISTS arch_roots)
            if(IS_DIRECTORY "${arch_root}")
                list(APPEND MEGA_MOE_CANN_ROOTS "${arch_root}")
            endif()
        endforeach()
    endif()
endforeach()
list(REMOVE_DUPLICATES MEGA_MOE_CANN_ROOTS)

set(MEGA_MOE_CANN_HOST_INCLUDES)
foreach(prefix IN LISTS MEGA_MOE_CANN_ROOTS)
    foreach(suffix IN ITEMS
            include
            include/toolchain
            include/experiment/hccl/external
            include/experiment/platform
            include/experiment/metadef
            include/experiment/runtime
            include/op_common
            include/op_common/op_host
            include/ascendc/include
            include/ascendc/include/highlevel_api
            include/ascendc/include/highlevel_api/tiling
            include/ascendc/host_api
            include/tiling
            asc/include
            asc/include/tiling
            ascendc/include/highlevel_api
            ascendc/include/highlevel_api/tiling
            tikcpp/tikcfw
            tikcpp/tikcfw/tiling
            compiler/tikcpp/tikcfw
            compiler/tikcpp/tikcfw/tiling
            pkg_inc
            pkg_inc/base
            pkg_inc/runtime
            pkg_inc/version
            pkg_inc/profiling
            pkg_inc/op_common
            pkg_inc/op_common/op_host
            pkg_inc/hccl
            runtime/include
            runtime/pkg_inc
            runtime/pkg_inc/version)
        if(IS_DIRECTORY "${prefix}/${suffix}")
            list(APPEND MEGA_MOE_CANN_HOST_INCLUDES "${prefix}/${suffix}")
        endif()
    endforeach()
endforeach()
list(REMOVE_DUPLICATES MEGA_MOE_CANN_HOST_INCLUDES)

# Validate all external CANN host headers at configure time so a non-standard
# SDK layout reports every missing header at once instead of one per compile.
set(MEGA_MOE_REQUIRED_CANN_HEADERS
    acl/acl.h
    acl/acl_dump.h
    ascendc/host_api/tiling/template_argument.h
    base/err_msg.h
    exe_graph/runtime/storage_shape.h
    exe_graph/runtime/tiling_context.h
    graph/ge_error_codes.h
    graph/types.h
    graph/utils/type_utils.h
    hccl/hcom.h
    kernel_tiling/kernel_tiling.h
    platform/platform_ascendc.h
    platform/platform_info.h
    platform/platform_infos_def.h
    register/op_def_registry.h
    register/op_impl_registry.h
    register/tilingdata_base.h
    runtime/rt_external_base.h
    securec.h
    tiling/tiling_api.h
)
if(BUILD_OPEN_PROJECT)
    list(APPEND MEGA_MOE_REQUIRED_CANN_HEADERS hccl/hccl_rank_graph.h)
endif()

set(MEGA_MOE_MISSING_CANN_HEADERS)
foreach(header IN LISTS MEGA_MOE_REQUIRED_CANN_HEADERS)
    string(MAKE_C_IDENTIFIER "${header}" header_key)
    find_path(MEGA_MOE_CANN_HEADER_${header_key}
        NAMES "${header}"
        PATHS ${MEGA_MOE_CANN_HOST_INCLUDES}
        NO_DEFAULT_PATH
    )
    if(NOT MEGA_MOE_CANN_HEADER_${header_key})
        list(APPEND MEGA_MOE_MISSING_CANN_HEADERS "${header}")
    endif()
endforeach()
find_path(MEGA_MOE_CANN_HEADER_err_mgr
    NAMES error_manager/error_manager.h err_mgr.h
    PATHS ${MEGA_MOE_CANN_HOST_INCLUDES}
    NO_DEFAULT_PATH
)
if(NOT MEGA_MOE_CANN_HEADER_err_mgr)
    list(APPEND MEGA_MOE_MISSING_CANN_HEADERS "error_manager/error_manager.h or err_mgr.h")
endif()
if(MEGA_MOE_MISSING_CANN_HEADERS)
    message(FATAL_ERROR
        "mega_moe_arch22: missing CANN host headers:\n  "
        "${MEGA_MOE_MISSING_CANN_HEADERS}\n"
        "Searched CANN roots: ${MEGA_MOE_CANN_ROOTS}")
endif()

foreach(optional_header IN ITEMS version/asc_devkit_version.h version/runtime_version.h version/metadef_version.h)
    string(MAKE_C_IDENTIFIER "${optional_header}" header_key)
    find_path(MEGA_MOE_CANN_HEADER_${header_key}
        NAMES "${optional_header}"
        PATHS ${MEGA_MOE_CANN_HOST_INCLUDES}
        NO_DEFAULT_PATH
    )
    if(MEGA_MOE_CANN_HEADER_${header_key})
        message(STATUS "mega_moe_arch22: found ${optional_header} in ${MEGA_MOE_CANN_HEADER_${header_key}}")
    else()
        message(STATUS "mega_moe_arch22: optional ${optional_header} not shipped; using compat fallback")
    endif()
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
