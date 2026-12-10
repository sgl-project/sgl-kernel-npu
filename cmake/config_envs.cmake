# find python binary
find_program(PYTHON_EXECUTABLE NAMES python3)

if (NOT EXISTS ${PYTHON_EXECUTABLE})
    message(FATAL_ERROR "python3 is not found, install python firstly")
endif ()

# get torch path, torch npu path, pybind11 path via python script
execute_process(
        COMMAND "${PYTHON_EXECUTABLE}" "-c"
        "import os
import torch
import torch_npu
import pybind11

print(os.path.realpath(os.path.dirname(torch.__file__)))
print(os.path.realpath(os.path.dirname(torch_npu.__file__)))
print(os.path.realpath(os.path.dirname(pybind11.__file__)))
print(torch.compiled_with_cxx11_abi())
print(torch.__version__)
        "
        RESULT_VARIABLE EXEC_RESULT
        OUTPUT_VARIABLE OUTPUT_ENV_DEFINES
        OUTPUT_STRIP_TRAILING_WHITESPACE)

if(NOT EXEC_RESULT STREQUAL "0")
    message(FATAL_ERROR "The build Python must provide torch, torch_npu and pybind11")
endif()

# Use one field per line so paths can contain spaces.
string(REPLACE "\n" ";" env_fields "${OUTPUT_ENV_DEFINES}")
list(LENGTH env_fields field_count)
if(NOT field_count EQUAL 5)
    message(FATAL_ERROR "Expected five fields from the Torch build environment probe")
endif()
list(GET env_fields 0 TORCH_DIR)
list(GET env_fields 1 TORCH_NPU_DIR)
list(GET env_fields 2 PYBIND11_DIR)
list(GET env_fields 3 TORCH_API_ENABLED)
list(GET env_fields 4 TORCH_VERSION)

message(STATUS "SOC_VERSION=${SOC_VERSION}")
message(STATUS "TORCH_DIR=${TORCH_DIR}")
message(STATUS "TORCH_NPU_DIR=${TORCH_NPU_DIR}")
message(STATUS "PYBIND11_DIR=${PYBIND11_DIR}")
message(STATUS "TORCH_VERSION=${TORCH_VERSION}")

include("${CMAKE_CURRENT_LIST_DIR}/torch_cxx_standard.cmake")

# set _GLIBCXX_USE_CXX11_ABI
if(TORCH_API_ENABLED STREQUAL "True")
    add_compile_options(-D_GLIBCXX_USE_CXX11_ABI=1)
    message(STATUS "_GLIBCXX_USE_CXX11_ABI=1")
else()
    add_compile_options(-D_GLIBCXX_USE_CXX11_ABI=0)
    message(STATUS "_GLIBCXX_USE_CXX11_ABI=0")
endif()
