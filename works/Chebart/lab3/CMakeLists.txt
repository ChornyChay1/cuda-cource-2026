cmake_minimum_required(VERSION 3.20)
project(lab3 LANGUAGES CXX CUDA)

find_package(CUDAToolkit REQUIRED)

set(LODEPNG_BUILD_DIR "${CMAKE_CURRENT_BINARY_DIR}/lodepng")
configure_file(third_party/lodepng/lodepng.header "${LODEPNG_BUILD_DIR}/lodepng.h" COPYONLY)
configure_file(third_party/lodepng/lodepng.source "${LODEPNG_BUILD_DIR}/lodepng.cpp" COPYONLY)
add_library(lodepng STATIC "${LODEPNG_BUILD_DIR}/lodepng.cpp")

add_executable(submission src/main.cu src/kernels_baseline.cu src/kernels_optimized.cu src/utils.cu)
add_executable(submission_baseline EXCLUDE_FROM_ALL src/main.cu src/kernels_baseline.cu
                                                    src/utils.cu)
target_compile_definitions(submission_baseline PRIVATE SOBEL_BASELINE)

foreach(target submission submission_baseline)
  target_include_directories(${target} PRIVATE include)
  target_link_libraries(${target} PRIVATE CUDA::cudart lodepng)
  target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
  set_target_properties(
    ${target}
    PROPERTIES CXX_STANDARD 17
               CXX_STANDARD_REQUIRED ON
               CUDA_STANDARD 17
               CUDA_STANDARD_REQUIRED ON)
endforeach()

add_executable(check_sobel EXCLUDE_FROM_ALL src/validation.cu src/sobel_reference.cu src/utils.cu)
target_link_libraries(check_sobel PRIVATE CUDA::cudart lodepng)
set_target_properties(check_sobel PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)

option(SOBEL_USE_NPP "Use NVIDIA NPP in check_sobel when available" ON)
if(SOBEL_USE_NPP
   AND TARGET CUDA::nppif
   AND TARGET CUDA::nppc)
  find_path(SOBEL_NPP_INCLUDE_DIR nppcore.h HINTS ${CUDAToolkit_INCLUDE_DIRS})
  if(SOBEL_NPP_INCLUDE_DIR AND EXISTS "${SOBEL_NPP_INCLUDE_DIR}/nppi_filtering_functions.h")
    target_compile_definitions(check_sobel PRIVATE SOBEL_USE_NPP)
    target_include_directories(check_sobel SYSTEM PRIVATE "${SOBEL_NPP_INCLUDE_DIR}")
    target_link_libraries(check_sobel PRIVATE CUDA::nppif CUDA::nppc)
  endif()
endif()
