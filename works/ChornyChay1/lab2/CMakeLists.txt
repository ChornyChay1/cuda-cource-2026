cmake_minimum_required(VERSION 3.18)
project(lab2 LANGUAGES CXX CUDA)

find_package(CUDAToolkit REQUIRED)

add_executable(submission src/main.cu)
set_target_properties(submission PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES)
target_link_libraries(submission PRIVATE CUDA::cublas)
