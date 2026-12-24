# SPDX-License-Identifier: Apache-2.0
# Native selection feeds both the wheel manifest and the Torch adapter build.
if(NOT SGL_ARCH_VERSION STREQUAL "2201")
    return()
endif()
if(PROJECT_NAME STREQUAL "sgl_cann_ops")
    if(NOT SGL_NATIVE_OPERATORS STREQUAL "ALL")
        return()
    endif()
elseif(PROJECT_NAME STREQUAL "sgl_cann_torch")
    if(NOT "o_proj_allreduce" IN_LIST SGL_HOST_OPERATORS)
        return()
    endif()
else()
    return()
endif()

set(o_proj_sdk "$ENV{ASCEND_HOME_PATH}")
find_file(SGL_O_PROJ_ASCENDC_CMAKE ascendc.cmake
    PATHS "${o_proj_sdk}" "${o_proj_sdk}/${CMAKE_HOST_SYSTEM_PROCESSOR}-linux"
    PATH_SUFFIXES tools/tikcpp/ascendc_kernel_cmake
        compiler/tikcpp/ascendc_kernel_cmake ascendc_devkit/tikcpp/samples/cmake
    NO_DEFAULT_PATH)
find_program(SGL_O_PROJ_OBJCOPY NAMES objcopy llvm-objcopy)
# The SDK's inline channel descriptor initializers use memset_s.
find_library(SGL_O_PROJ_SECUREC c_sec PATHS "${o_proj_sdk}/lib64" NO_DEFAULT_PATH)
if(NOT SGL_O_PROJ_ASCENDC_CMAKE OR NOT SGL_O_PROJ_OBJCOPY OR NOT SGL_O_PROJ_SECUREC)
    if(PROJECT_NAME STREQUAL "sgl_cann_torch")
        message(FATAL_ERROR "Missing AscendC, objcopy or c_sec for selected o_proj_allreduce")
    endif()
    message(STATUS "Skipping o_proj_allreduce (AscendC, objcopy or c_sec unavailable)")
    return()
endif()

if(PROJECT_NAME STREQUAL "sgl_cann_ops")
    # Discovery precedes enable_language(CXX). Check the actual headers without
    # loading torch_npu or requiring a link-time HCCL dependency.
    execute_process(COMMAND "${Python3_EXECUTABLE}" -c [=[
import importlib.util
import pathlib
spec = importlib.util.find_spec("torch_npu")
raise SystemExit(not (spec and spec.origin and (pathlib.Path(spec.origin).parent /
    "include/torch_npu/csrc/aten/common/from_blob.h").is_file()))
]=] RESULT_VARIABLE missing_header)
    if(NOT missing_header EQUAL 0)
        message(STATUS "Skipping o_proj_allreduce (missing torch_npu from_blob.h)")
        return()
    endif()
    if(CMAKE_CXX_COMPILER)
        set(o_proj_cxx "${CMAKE_CXX_COMPILER}")
    elseif(NOT "$ENV{CXX}" STREQUAL "")
        separate_arguments(o_proj_cxx NATIVE_COMMAND "$ENV{CXX}")
    else()
        set(o_proj_cxx c++)
    endif()
    # Also check the two inline initializers and the channel fields used at setup.
    file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/check_hccl.cpp" CONTENT [=[
#include "hccl_api.h"
void check_hccl_headers() {
    HcclCommConfig config{};
    HcclCommConfigInit(&config);
    config.hcclBufferSize = 1;
    HcclChannelDesc desc{};
    HcclChannelDescInit(&desc, 1);
    desc.remoteRank = 1;
    desc.channelProtocol = COMM_PROTOCOL_HCCS;
    (void)COMM_ENGINE_AICPU_TS;
}
]=] @ONLY)
    execute_process(COMMAND ${o_proj_cxx} -std=c++17 -fsyntax-only
        "-I${CMAKE_CURRENT_SOURCE_DIR}/op_host"
        "-I${o_proj_sdk}/include" "-I${o_proj_sdk}/include/hccl" "-I${o_proj_sdk}/include/hcomm"
        "${CMAKE_CURRENT_BINARY_DIR}/check_hccl.cpp"
        RESULT_VARIABLE probe_status ERROR_VARIABLE probe_error)
    if(NOT probe_status EQUAL 0)
        message(STATUS "Skipping o_proj_allreduce (incompatible HCCL headers): ${probe_error}")
        return()
    endif()
endif()

sgl_register_operator(
    ID o_proj_allreduce
    EXECUTION_UNIT HOST
    SUPPORTED_ARCHS 2201
    CPP_SOURCES op_host/hccl_context.cpp op_host/soc_guard.cpp
    TORCH_ADAPTER op_host/torch_binding.cpp
)

function(sgl_configure_o_proj_host)
    if(TARGET sgl_host_operators AND "o_proj_allreduce" IN_LIST host_operators)
        set_property(SOURCE "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/op_host/hccl_context.cpp"
            TARGET_DIRECTORY sgl_host_operators APPEND PROPERTY INCLUDE_DIRECTORIES
            "${ASCEND_CANN_PACKAGE_PATH}/include" "${ASCEND_CANN_PACKAGE_PATH}/include/hccl"
            "${ASCEND_CANN_PACKAGE_PATH}/include/hcomm")
    endif()
endfunction()
if(PROJECT_NAME STREQUAL "sgl_cann_ops")
    cmake_language(DEFER DIRECTORY "${CMAKE_SOURCE_DIR}" CALL sgl_configure_o_proj_host)
    return()
endif()

set(ASCEND_HOME_PATH "${o_proj_sdk}")
set(ASCEND_CANN_PACKAGE_PATH "${o_proj_sdk}")
set(SOC_VERSION Ascend910_9382)
set(RUN_MODE npu)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
include("${SGL_O_PROJ_ASCENDC_CMAKE}")
ascendc_library(o_proj_allreduce_kernel STATIC "${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/o_proj_allreduce.cpp")
if(TARGET o_proj_allreduce_kernel_interface)
    set_property(TARGET o_proj_allreduce_kernel_interface APPEND PROPERTY HOST_COMPILE_OPTIONS -fPIC)
endif()

# Scope the SoC guard to AscendC's registration objects. Wrapping the symbol
# on libsgl_kernel_npu.so itself would also intercept unrelated operators.
set(guarded_archive "${CMAKE_CURRENT_BINARY_DIR}/libo_proj_allreduce_guarded.a")
add_custom_command(OUTPUT "${guarded_archive}"
    COMMAND "${SGL_O_PROJ_OBJCOPY}" --redefine-sym aclrtGetSocName=sgl_o_proj_checked_soc_name
        "$<TARGET_FILE:o_proj_allreduce_kernel>" "${guarded_archive}"
    DEPENDS o_proj_allreduce_kernel "$<TARGET_FILE:o_proj_allreduce_kernel>"
    VERBATIM)
add_custom_target(o_proj_guarded_kernel DEPENDS "${guarded_archive}")
set_property(TARGET o_proj_guarded_kernel PROPERTY SGL_ARCHIVE "${guarded_archive}")

function(sgl_link_o_proj_allreduce)
    get_target_property(archive o_proj_guarded_kernel SGL_ARCHIVE)
    find_library(SGL_O_PROJ_RUNTIME runtime PATHS "${sdk}/lib64" NO_DEFAULT_PATH REQUIRED)
    add_dependencies(sgl_kernel_npu o_proj_guarded_kernel)
    target_link_libraries(sgl_kernel_npu PRIVATE
        "-Wl,--whole-archive" "${archive}" "-Wl,--no-whole-archive"
        "${SGL_O_PROJ_RUNTIME}" "${SGL_O_PROJ_SECUREC}")
endfunction()
cmake_language(DEFER DIRECTORY "${CMAKE_SOURCE_DIR}" CALL sgl_link_o_proj_allreduce)
