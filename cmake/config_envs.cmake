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

print()
print('__SGL_ENV_FIELD__:TORCH_DIR=', os.path.realpath(os.path.dirname(torch.__file__)), sep='')
print('__SGL_ENV_FIELD__:TORCH_NPU_DIR=', os.path.realpath(os.path.dirname(torch_npu.__file__)), sep='')
print('__SGL_ENV_FIELD__:PYBIND11_DIR=', os.path.realpath(os.path.dirname(pybind11.__file__)), sep='')
print('__SGL_ENV_FIELD__:TORCH_API_ENABLED=', torch.compiled_with_cxx11_abi(), sep='')
print('__SGL_ENV_FIELD__:TORCH_VERSION=', torch.__version__, sep='')
        "
        RESULT_VARIABLE EXEC_RESULT
        OUTPUT_VARIABLE OUTPUT_ENV_DEFINES
        ERROR_VARIABLE EXEC_ERROR)

set(torch_probe_error "")
if(NOT EXEC_RESULT STREQUAL "0")
    set(torch_probe_error "Torch build environment probe failed (${EXEC_RESULT})")
else()
    # Read only labeled lines so Python startup logs and spaces in paths are harmless.
    set(missing_fields)
    foreach(field IN ITEMS TORCH_DIR TORCH_NPU_DIR PYBIND11_DIR TORCH_API_ENABLED TORCH_VERSION)
        string(REGEX MATCH "(^|\n)__SGL_ENV_FIELD__:${field}=([^\r\n]+)" record "${OUTPUT_ENV_DEFINES}")
        if(record)
            set(${field} "${CMAKE_MATCH_2}")
        else()
            list(APPEND missing_fields "${field}")
        endif()
    endforeach()
    if(missing_fields)
        list(JOIN missing_fields ", " missing_fields)
        set(torch_probe_error "Torch build environment probe did not report ${missing_fields}")
    endif()
endif()

if(torch_probe_error)
    message(FATAL_ERROR
        "${torch_probe_error}\nPython stderr:\n${EXEC_ERROR}\nPython stdout:\n${OUTPUT_ENV_DEFINES}")
endif()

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
