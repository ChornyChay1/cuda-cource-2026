cmake_minimum_required(VERSION 3.18)
project(lab2 LANGUAGES CXX CUDA)

find_package(CUDAToolkit REQUIRED)

add_executable(submission src/main.cpp src/gpu.cu src/kernels.cu)
target_compile_features(submission PRIVATE cxx_std_17)
target_link_libraries(submission PRIVATE CUDA::cublas)

add_executable(bank_demo src/bank_demo.cu)
target_compile_features(bank_demo PRIVATE cxx_std_17)

set_target_properties(
  submission bank_demo
  PROPERTIES CUDA_STANDARD 17
             CUDA_STANDARD_REQUIRED ON
             RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/$<0:>")
