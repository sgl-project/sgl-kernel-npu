# Leveled host-side logging (issue Ascend/sglang#1431).
# C++17 standard library + POSIX only: no torch, no CANN headers, so this
# target also configures and tests on a plain CPU host without the SDK.
cmake_minimum_required(VERSION 3.20)

if(NOT TARGET sgl_kernel_npu_logging)
    add_library(sgl_kernel_npu_logging STATIC logging.cpp)
    target_include_directories(sgl_kernel_npu_logging PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_compile_features(sgl_kernel_npu_logging PUBLIC cxx_std_17)
    set_target_properties(sgl_kernel_npu_logging PROPERTIES
        POSITION_INDEPENDENT_CODE ON
        CXX_EXTENSIONS OFF)
    find_package(Threads REQUIRED)
    target_link_libraries(sgl_kernel_npu_logging PUBLIC Threads::Threads)
endif()

# Standalone CPU test; opt-in so operator builds are unaffected.
option(SGL_BUILD_LOGGING_TESTS "Build the logging module CPU test" OFF)
if(SGL_BUILD_LOGGING_TESTS)
    enable_testing()
    add_executable(sgl_logging_test tests/test_logging.cpp)
    target_link_libraries(sgl_logging_test PRIVATE sgl_kernel_npu_logging)
    add_test(NAME sgl_logging_test COMMAND sgl_logging_test)
endif()
