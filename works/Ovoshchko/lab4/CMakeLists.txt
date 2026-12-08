cmake_minimum_required(VERSION 3.20)
project(lab4 LANGUAGES CXX CUDA)

find_package(CUDAToolkit REQUIRED)

set(CUDNN_HINTS "${CUDNN_ROOT}" "$ENV{CUDNN_ROOT}" "$ENV{CONDA_PREFIX}")
find_path(
  CUDNN_INCLUDE_DIR cudnn.h
  HINTS ${CUDNN_HINTS} ${CUDAToolkit_INCLUDE_DIRS}
  PATH_SUFFIXES include)
find_library(
  CUDNN_LIBRARY cudnn
  HINTS ${CUDNN_HINTS} "${CUDAToolkit_LIBRARY_DIR}"
  PATH_SUFFIXES lib lib64)
if(NOT CUDNN_INCLUDE_DIR OR NOT CUDNN_LIBRARY)
  message(FATAL_ERROR "cuDNN not found. Set -DCUDNN_ROOT to its installation directory.")
endif()

add_library(lab4_core STATIC src/model/mlp.cu src/kernels/kernels.cu src/io/checkpoint_io.cpp)
target_include_directories(lab4_core PUBLIC include "${CUDNN_INCLUDE_DIR}")
target_link_libraries(lab4_core PUBLIC CUDA::cudart CUDA::cublas "${CUDNN_LIBRARY}")

add_executable(submission src/app/main.cpp src/app/application.cpp src/io/data_io.cpp)
add_executable(gradcheck EXCLUDE_FROM_ALL tests/gradcheck.cu)
add_executable(reduce_check EXCLUDE_FROM_ALL tests/reduce_check.cu)
foreach(target submission gradcheck reduce_check)
  target_link_libraries(${target} PRIVATE lab4_core)
endforeach()
set_target_properties(
  lab4_core submission gradcheck reduce_check
  PROPERTIES CXX_STANDARD 17
             CXX_STANDARD_REQUIRED ON
             CUDA_STANDARD 17
             CUDA_STANDARD_REQUIRED ON)
