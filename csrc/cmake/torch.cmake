# Torch headers and ABI flags shared by HOST implementations and Torch adapters.
include("${CMAKE_CURRENT_LIST_DIR}/../../cmake/torch_cxx_standard.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../../cmake/torch_probe.cmake")
find_package(Python3 REQUIRED COMPONENTS Interpreter Development)
sgl_probe_torch("${Python3_EXECUTABLE}" [[
import pathlib
import torch
import torch_npu

print()
print('__SGL_ENV_FIELD__:torch_prefix=', torch.utils.cmake_prefix_path, sep='')
print('__SGL_ENV_FIELD__:torch_npu_root=', pathlib.Path(torch_npu.__file__).parent, sep='')
print('__SGL_ENV_FIELD__:torch_version=', torch.__version__, sep='')
]] torch_prefix torch_npu_root torch_version)
list(PREPEND CMAKE_PREFIX_PATH "${torch_prefix}")
find_package(Torch REQUIRED)
separate_arguments(torch_flags NATIVE_COMMAND "${TORCH_CXX_FLAGS}")
