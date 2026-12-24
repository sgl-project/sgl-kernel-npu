# =====================================================
# Detect CANN version include path globally
# =====================================================
aux_source_directory(${CMAKE_CURRENT_SOURCE_DIR} ops_srcs)

if(DEEPEP_CANN_VERSION_NUM LESS DEEPEP_LAYERED_MIN_CANN_VERSION)
    list(REMOVE_ITEM ops_srcs
        ${CMAKE_CURRENT_SOURCE_DIR}/cam_moe_layered_infer.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/cam_moe_dispatch_normal_layered.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/cam_moe_combine_normal_layered.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/notify_dispatch_normal_layered.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/cam_moe_dispatch_normal_layered_tiling.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/cam_moe_combine_normal_layered_tiling.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/notify_dispatch_normal_layered_tiling.cc)
    message(STATUS "CANN ${DEEPEP_CANN_VERSION_NUM} < ${DEEPEP_LAYERED_MIN_CANN_VERSION}: layered host ops disabled")
endif()

set(a5_fused_deep_moe_host_dir ${CMAKE_CURRENT_SOURCE_DIR}/fused_deep_moe_a5)
set(_DEEPEP_COMMON_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../common/include")
set(op_codegen_options -g -I${_DEEPEP_COMMON_INCLUDE_DIR}
    -DDEEPEP_CANN_VERSION_NUM=${DEEPEP_CANN_VERSION_NUM}
    -DDEEPEP_LAYERED_MIN_CANN_VERSION=${DEEPEP_LAYERED_MIN_CANN_VERSION})
if(DEEPEP_USE_MX_FUSED_MOE)
    list(REMOVE_ITEM ops_srcs
        ${CMAKE_CURRENT_SOURCE_DIR}/dispatch_ffn_combine_def.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/dispatch_ffn_combine_infer.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/dispatch_ffn_combine_tiling.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/fused_deep_moe.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/fused_deep_moe_infer.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/fused_deep_moe_tiling.cpp)
    list(APPEND ops_srcs
        ${a5_fused_deep_moe_host_dir}/fused_deep_moe.cpp
        ${a5_fused_deep_moe_host_dir}/fused_deep_moe_infer.cpp
        ${a5_fused_deep_moe_host_dir}/fused_deep_moe_tiling.cpp)
    list(APPEND op_codegen_options -DDEEPEP_USE_MX_FUSED_MOE)
endif()
if("${ASCEND_COMPUTE_UNIT}" MATCHES "^ascend950")
    list(APPEND op_codegen_options -D__DAV_C310__)
endif()

#1、使用npu_op_code_gen生成aclnn单算子调用代码、入图所需的原型定义代码等。
npu_op_code_gen(
     SRC ${ops_srcs}                                                           # Host侧实现文件集合
     PACKAGE ${package_name}                                                   # 与npu_op_package的package_name对应
     COMPILE_OPTIONS ${op_codegen_options}                                     # 编译选项
     OUT_DIR ${ASCEND_AUTOGEN_PATH}                                            # 指定生成文件的保存路径
)

#2、单算子调用场景，使用npu_op_library编译aclnn单算子调用库。
file(GLOB_RECURSE pregen_file
    "${CMAKE_CURRENT_SOURCE_DIR}/op_api/*"
)
if(DEEPEP_CANN_VERSION_NUM LESS DEEPEP_LAYERED_MIN_CANN_VERSION)
    list(REMOVE_ITEM pregen_file
        "${CMAKE_CURRENT_SOURCE_DIR}/op_api/aclnn_notify_dispatch_normal_layered.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/op_api/aclnn_notify_dispatch_normal_layered.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/op_api/aclnn_cam_moe_dispatch_normal_layered.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/op_api/aclnn_cam_moe_dispatch_normal_layered.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/op_api/aclnn_cam_moe_combine_normal_layered.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/op_api/aclnn_cam_moe_combine_normal_layered.h")
endif()
if(DEEPEP_USE_MX_FUSED_MOE)
    list(REMOVE_ITEM pregen_file
        "${CMAKE_CURRENT_SOURCE_DIR}/op_api/aclnn_dispatch_ffn_combine.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/op_api/aclnn_dispatch_ffn_combine.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/op_api/aclnn_fused_deep_moe.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/op_api/aclnn_fused_deep_moe.h")
    file(GLOB_RECURSE a5_pregen_file "${a5_fused_deep_moe_host_dir}/op_api/*")
    list(APPEND pregen_file ${a5_pregen_file})
endif()
message(STATUS ">>> [DEBUG] ASCEND_COMPUTE_UNIT = ${ASCEND_COMPUTE_UNIT}")
file(COPY ${pregen_file} DESTINATION ${ASCEND_AUTOGEN_PATH})
file(GLOB aclnn_src ${ASCEND_AUTOGEN_PATH}/aclnn*.cpp)
if(DEEPEP_CANN_VERSION_NUM LESS DEEPEP_LAYERED_MIN_CANN_VERSION)
    foreach(_aclnn_source IN LISTS aclnn_src)
        get_filename_component(_aclnn_name "${_aclnn_source}" NAME)
        string(TOLOWER "${_aclnn_name}" _aclnn_name_lower)
        if(_aclnn_name_lower MATCHES "layered")
            list(REMOVE_ITEM aclnn_src "${_aclnn_source}")
        endif()
    endforeach()
endif()
file(GLOB autogen_aclnn_src ${ASCEND_AUTOGEN_PATH}/aclnnInner_*.cpp)                # 将通过npu_op_code_gen生成的aclnn相关源文件添加至源文件列表中

set_source_files_properties(${autogen_aclnn_src} PROPERTIES GENERATED TRUE)    # 设置对应的文件属性为编译过程中生成的文件
npu_op_library(cust_opapi ACLNN                                                # 指定library名称与类型，以及参与编译的源文件
     ${aclnn_src}
)
target_include_directories(cust_opapi PRIVATE ${_DEEPEP_COMMON_INCLUDE_DIR})
target_compile_options(cust_opapi PRIVATE                                      # 为对应library添加编译选项，与通用的cmake语法一致
     -fvisibility=hidden
)
if("${ASCEND_COMPUTE_UNIT}" MATCHES "^ascend950")
    target_compile_definitions(cust_opapi PRIVATE __DAV_C310__)
endif()

#3、算子入图场景，使用npu_op_library编译算子入图所需的算子原型库。
file(GLOB proto_src ${ASCEND_AUTOGEN_PATH}/op_proto.cc)                        # 将通过npu_op_code_gen生成的原型定义相关源文件添加至源文件列表中
set_source_files_properties(${proto_src} PROPERTIES GENERATED TRUE)            # 设置对应的文件属性为编译过程中生成的文件
npu_op_library(cust_op_proto GRAPH                                             # 指定library名称与类型，以及参与编译的源文件
     ${ops_srcs}
     ${proto_src}
)
target_include_directories(cust_op_proto PRIVATE ${_DEEPEP_COMMON_INCLUDE_DIR})
target_compile_options(cust_op_proto PRIVATE                                   # 为对应library添加编译选项，与通用的cmake语法一致
     -fvisibility=hidden
)
if("${ASCEND_COMPUTE_UNIT}" MATCHES "^ascend950")
    target_compile_definitions(cust_op_proto PRIVATE __DAV_C310__)
endif()

#4、使用npu_op_library编译Tiling相关库。
file(GLOB fallback_src ${ASCEND_AUTOGEN_PATH}/fallback_*.cpp)                  # 将通过npu_op_code_gen生成的Tiling相关源文件添加至源文件列表中
                                                                               # 若算子配置了EnableFallBack会生成该文件
set_source_files_properties(${fallback_src} PROPERTIES GENERATED TRUE)         # 设置对应的文件属性为编译过程中生成的文件
npu_op_library(cust_optiling  TILING                                           # 指定library名称与类型，以及参与编译的源文件
     ${ops_srcs}
     ${fallback_src}
)
target_include_directories(cust_optiling PRIVATE ${_DEEPEP_COMMON_INCLUDE_DIR})
target_compile_options(cust_optiling PRIVATE                                   # 为对应library添加编译选项，与通用的cmake语法一致
     -fvisibility=hidden
)
if("${ASCEND_COMPUTE_UNIT}" MATCHES "^ascend950")
    target_compile_definitions(cust_optiling PRIVATE __DAV_C310__)
endif()
if(DEEPEP_USE_MX_FUSED_MOE)
    target_compile_definitions(cust_opapi PRIVATE DEEPEP_USE_MX_FUSED_MOE)
    target_compile_definitions(cust_op_proto PRIVATE DEEPEP_USE_MX_FUSED_MOE)
    target_compile_definitions(cust_optiling PRIVATE DEEPEP_USE_MX_FUSED_MOE)
endif()

#5、使用npu_op_package_add添加上述Host侧库到对应package中。
npu_op_package_add(${package_name}                                             # 与npu_op_package的package_name对应
     LIBRARY                                                                   # 添加Host侧相关library，library名称与前述步骤的library名称对应
          cust_optiling
          cust_opapi
          cust_op_proto
)
