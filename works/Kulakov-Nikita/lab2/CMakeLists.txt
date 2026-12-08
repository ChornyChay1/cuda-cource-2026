cmake_minimum_required(VERSION 3.20)
project(lab2 LANGUAGES CXX CUDA)

find_package(CUDAToolkit REQUIRED)

add_executable(submission src/main.cu)

target_link_libraries(submission PRIVATE CUDA::cudart CUDA::cublas)

target_compile_features(submission PRIVATE cxx_std_17)
set_property(TARGET submission PROPERTY CXX_STANDARD 17)
set_property(TARGET submission PROPERTY CUDA_STANDARD 17)
set_property(TARGET submission PROPERTY CUDA_STANDARD_REQUIRED ON)

target_compile_options(submission PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
