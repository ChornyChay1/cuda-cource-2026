cmake_minimum_required(VERSION 3.18)
project(lab3 LANGUAGES CXX CUDA)

set(PNG_DIR "${CMAKE_CURRENT_BINARY_DIR}/lodepng")
configure_file(vendor/lodepng.header "${PNG_DIR}/lodepng.h" COPYONLY)
configure_file(vendor/lodepng.source "${PNG_DIR}/lodepng.cpp" COPYONLY)

add_executable(submission src/main.cu src/image.cpp "${PNG_DIR}/lodepng.cpp")
target_include_directories(submission PRIVATE "${PNG_DIR}")
set_target_properties(
  submission
  PROPERTIES CXX_STANDARD 17
             CXX_STANDARD_REQUIRED YES
             CUDA_STANDARD 17
             CUDA_STANDARD_REQUIRED YES)
target_compile_options(submission PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
