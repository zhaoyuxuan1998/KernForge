# CMake 版本至少是 3.24
cmake_minimum_required(VERSION 3.24)

# CUDA 架构要在 project() 启用 CUDA 编译器前设置。
# 默认使用 RTX 5070 Ti (SM 120)，允许 CMake 参数或 CUDAARCHS 覆盖。
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND "$ENV{CUDAARCHS}" STREQUAL "")
    set(CMAKE_CUDA_ARCHITECTURES 120 CACHE STRING "CUDA architectures for KernForge")
endif()

project(KernForge
    VERSION 0.1.0
    LANGUAGES CXX CUDA
)

# C++ / CUDA 编译标准
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# CUDA 算子库
add_library(kernforge SHARED
    csrc/norm/rmsnorm/rmsnorm.cu
)

# 暴露公共头文件目录
target_include_directories(kernforge
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

# CUDA 编译选项
set_target_properties(kernforge PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
)

add_executable(bench_rmsnorm benchmarks/bench_rmsnorm.cu)
target_include_directories(bench_rmsnorm PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/norm/rmsnorm
)
target_link_libraries(bench_rmsnorm PRIVATE kernforge)

include(CTest)

if(BUILD_TESTING)
    add_executable(test_rmsnorm tests/test_rmsnorm.cu)
    target_include_directories(test_rmsnorm PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/csrc/norm/rmsnorm
    )
    target_link_libraries(test_rmsnorm PRIVATE kernforge)
    add_test(NAME rmsnorm COMMAND test_rmsnorm)
endif()
