cmake_minimum_required(VERSION 3.20)
project(lab1 LANGUAGES CXX CUDA)

# Основная часть
add_executable(submission src/main.cu src/kernel.cu)
target_include_directories(submission PRIVATE include)
set_target_properties(submission PROPERTIES CXX_STANDARD 17 CUDA_STANDARD 17)

# Тесты
add_executable(run_tests tests/run_test.cu src/kernel.cu tests/test.cu tests/timer.cu)
target_include_directories(run_tests PRIVATE include)
set_target_properties(run_tests PROPERTIES CXX_STANDARD 17 CUDA_STANDARD 17)
