cmake_minimum_required(VERSION 3.18)
project(lab4 LANGUAGES CXX CUDA)

find_package(CUDAToolkit REQUIRED)
find_path(
  CUDNN_INCLUDE_DIR cudnn.h
  HINTS "${CUDNN_ROOT}" "$ENV{CUDNN_ROOT}" "$ENV{CONDA_PREFIX}" "${CUDAToolkit_LIBRARY_ROOT}"
  PATH_SUFFIXES include)
find_library(
  CUDNN_LIBRARY cudnn
  HINTS "${CUDNN_ROOT}" "$ENV{CUDNN_ROOT}" "$ENV{CONDA_PREFIX}" "${CUDAToolkit_LIBRARY_ROOT}"
  PATH_SUFFIXES lib lib64)
if(NOT CUDNN_INCLUDE_DIR OR NOT CUDNN_LIBRARY)
  message(FATAL_ERROR "Set CUDNN_ROOT to the directory containing cuDNN include/ and lib/.")
endif()

option(LAB4_SPLIT_LOSS "Use separate Map and Reduce kernels" OFF)
option(LAB4_SHARED_GRAD "Use tiled first-layer gradient kernel" OFF)

add_executable(submission src/main.cu src/model.cu)
if(LAB4_SPLIT_LOSS)
  target_compile_definitions(submission PRIVATE LAB4_SPLIT_LOSS)
endif()
if(LAB4_SHARED_GRAD)
  target_compile_definitions(submission PRIVATE LAB4_SHARED_GRAD)
endif()
target_include_directories(submission PRIVATE "${CUDNN_INCLUDE_DIR}")
target_link_libraries(submission PRIVATE CUDA::cudart CUDA::cublas "${CUDNN_LIBRARY}")
set_target_properties(
  submission
  PROPERTIES CXX_STANDARD 17
             CXX_STANDARD_REQUIRED YES
             CUDA_STANDARD 17
             CUDA_STANDARD_REQUIRED YES)
target_compile_options(submission PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

find_path(NVTX_INCLUDE_DIR nvtx3/nvToolsExt.h HINTS ${CUDAToolkit_INCLUDE_DIRS}
                                                    "$ENV{CONDA_PREFIX}/include")
if(NVTX_INCLUDE_DIR)
  target_include_directories(submission PRIVATE "${NVTX_INCLUDE_DIR}")
  target_compile_definitions(submission PRIVATE LAB4_NVTX)
  target_link_libraries(submission PRIVATE ${CMAKE_DL_LIBS})
endif()
