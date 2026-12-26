cmake_minimum_required(VERSION 3.20)
# CANN enumerates every indexer subdirectory to discover ACLNN declarations.
# These Torch adapters are built separately for the LongCat wheel.
if(NOT CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    return()
endif()
project(longcat_lsa_v2 LANGUAGES CXX)

get_filename_component(SGL_KERNEL_CSRC "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
include("${SGL_KERNEL_CSRC}/cmake/torch.cmake")

set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_HOME_PATH}")
if(NOT ASCEND_CANN_PACKAGE_PATH)
    message(FATAL_ERROR "Source the Ascend CANN set_env.sh before configuring")
endif()

find_library(TORCH_NPU_LIBRARY torch_npu PATHS "${torch_npu_root}/lib" NO_DEFAULT_PATH REQUIRED)
find_library(ACL_LIBRARY ascendcl PATHS "${ASCEND_CANN_PACKAGE_PATH}/lib64" NO_DEFAULT_PATH REQUIRED)
set(SOC_VERSION Ascend950DT_9572 CACHE STRING "Ascend 950 compiler target")
set(RUN_MODE npu)
set(vendor_indexer "${ASCEND_CANN_PACKAGE_PATH}/opp/built-in/op_impl/ai_core/tbe/impl/ops_transformer/ascendc/lightning_indexer_v2/op_kernel")
include("${ASCEND_CANN_PACKAGE_PATH}/tools/tikcpp/ascendc_kernel_cmake/ascendc.cmake")
ascendc_library(longcat_exact_device STATIC exact_lsa_kernel.cpp restore_windows.cpp decode_metadata.cpp)
ascendc_include_directories(longcat_exact_device PRIVATE "${vendor_indexer}")
ascendc_compile_definitions(longcat_exact_device PRIVATE LC_LSA_REDUCE_PAIR=1)

add_library(longcat_lsa_v2_exact SHARED torch_adapter.cpp)
target_link_libraries(longcat_lsa_v2_exact PRIVATE longcat_exact_device)

sgl_target_torch_standard(longcat_lsa_v2_exact "${torch_version}")
target_compile_options(longcat_lsa_v2_exact PRIVATE ${torch_flags})
target_include_directories(longcat_lsa_v2_exact PRIVATE
        "${torch_npu_root}/include" "${ASCEND_CANN_PACKAGE_PATH}/include" ${Python3_INCLUDE_DIRS})
target_link_libraries(longcat_lsa_v2_exact PRIVATE ${TORCH_LIBRARIES} "${TORCH_NPU_LIBRARY}" "${ACL_LIBRARY}")


install(TARGETS longcat_lsa_v2_exact LIBRARY DESTINATION lib)
